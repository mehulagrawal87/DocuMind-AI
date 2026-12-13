####################################################################
#                         import
####################################################################

import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import datetime
import gc
import glob
import html
import json
import os
import re
import shutil
import sqlite3
import sys
from pathlib import Path

if sqlite3.sqlite_version_info < (3, 35, 0):
    try:
        import pysqlite3

        sys.modules["sqlite3"] = pysqlite3
        sqlite3 = pysqlite3
    except ImportError:
        pass

from dotenv import load_dotenv
from chromadb.api.client import SharedSystemClient

from markdown_it import MarkdownIt

# Import openai and google_genai as main LLM services
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

# langchain prompts, memory, chains...
from langchain.prompts import PromptTemplate, ChatPromptTemplate
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory, ConversationSummaryBufferMemory

# document loaders
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    DirectoryLoader,
    CSVLoader,
    Docx2txtLoader,
)

# text_splitter
from langchain.text_splitter import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter,
)

# Import chroma as the vector store
from langchain_community.vectorstores import Chroma

# Contextual_compression
from langchain.retrievers.document_compressors import DocumentCompressorPipeline
from langchain_community.document_transformers import (
    EmbeddingsRedundantFilter,
    LongContextReorder,
)
from langchain.retrievers.document_compressors import EmbeddingsFilter
from langchain.retrievers import ContextualCompressionRetriever

# Cohere
from langchain.retrievers.document_compressors import CohereRerank

# HuggingFace
from langchain_community.embeddings import HuggingFaceInferenceAPIEmbeddings
from langchain_community.llms import HuggingFaceHub

# Import streamlit
import streamlit as st
import streamlit.components.v1 as components

####################################################################
#              Config: LLM services, assistant language,...
####################################################################
list_LLM_providers = [
    "Google Generative AI",
    "OpenAI",
    "HuggingFace",
]

PROVIDER_INFO = {
    "Google Generative AI": {
        "short": "Google",
        "key_label": "Google API Key - [Get an API key](https://aistudio.google.com/app/apikey)",
        "models": [
            "gemini-2.5-flash-lite",
            "gemini-2.5-flash",
            "gemini-3.5-flash-lite",
            "gemini-3.8-flash",
            "gemini-3-flash-preview",
            "gemini-3.1-flash-lite",
        ],
        "caption": "Gemini models & gemini-embedding-001",
    },
    "OpenAI": {
        "short": "OpenAI",
        "key_label": "OpenAI API Key - [Get an API key](https://platform.openai.com/account/api-keys)",
        "models": [
            "gpt-3.5-turbo-0125",
            "gpt-3.5-turbo",
            "gpt-4-turbo-preview",
        ],
        "caption": "GPT-3.5 & GPT-4 models",
    },
    "HuggingFace": {
        "short": "HuggingFace",
        "key_label": "HuggingFace API key - [Get an API key](https://huggingface.co/settings/tokens)",
        "models": ["mistralai/Mistral-7B-Instruct-v0.2"],
        "caption": "Free inference API access",
    },
}

dict_welcome_message = {
    "english": "Hello! I'm ready to answer questions about your knowledge base. Upload documents or load a saved store to begin.",
    "french": "Bonjour ! Je suis prêt à répondre aux questions sur votre base de connaissances.",
    "spanish": "¡Hola! Estoy listo para responder preguntas sobre tu base de conocimientos.",
    "german": "Hallo! Ich bin bereit, Fragen zu Ihrer Wissensdatenbank zu beantworten.",
    "russian": "Привет! Я готов ответить на вопросы по вашей базе знаний.",
    "chinese": "你好！我已准备好回答关于你知识库的问题。",
    "arabic": "مرحبًا! أنا جاهز للإجابة على الأسئلة المتعلقة بقاعدة المعرفة الخاصة بك.",
    "portuguese": "Olá! Estou pronto para responder perguntas sobre sua base de conhecimento.",
    "italian": "Ciao! Sono pronto a rispondere alle domande sulla tua base di conoscenza.",
    "Japanese": "こんにちは！ナレッジベースに関する質問にお答えできます。",
}

list_retriever_types = [
    "Vectorstore backed retriever",
    "Contextual compression",
    "Cohere reranker",
]

RETRIEVER_LABELS = {
    "Standard (Fast)": "Vectorstore backed retriever",
    "Deep Filter (Contextual)": "Contextual compression",
    "Cohere Rerank": "Cohere reranker",
}
RETRIEVER_LABELS_REV = {v: k for k, v in RETRIEVER_LABELS.items()}

TMP_DIR = Path(__file__).resolve().parent.joinpath("data", "tmp")
LOCAL_VECTOR_STORE_DIR = (
    Path(__file__).resolve().parent.joinpath("data", "vector_stores")
)
USER_SETTINGS_PATH = Path(__file__).resolve().parent.joinpath("data", ".user_settings.json")
TMP_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)

PERSISTED_KEYS = (
    "provider_label",
    "LLM_provider",
    "selected_model",
    "openai_api_key",
    "google_api_key",
    "cohere_api_key",
    "hf_api_key",
    "temperature",
    "top_p",
    "assistant_language",
    "retriever_type",
)

MD_RENDERER = MarkdownIt("commonmark", {"html": False, "breaks": True})

####################################################################
#            Page Config & Session State Initialization
####################################################################
st.set_page_config(
    page_title="DocuMind AI · Document Intelligence",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)


def load_persisted_settings():
    """Load saved provider/API settings from local disk and optional .env file."""
    load_dotenv()
    saved = {}
    if USER_SETTINGS_PATH.exists():
        try:
            saved = json.loads(USER_SETTINGS_PATH.read_text(encoding="utf-8"))
        except Exception:
            saved = {}
    env_fallbacks = {
        "google_api_key": "GOOGLE_API_KEY",
        "openai_api_key": "OPENAI_API_KEY",
        "hf_api_key": "HUGGINGFACEHUB_API_TOKEN",
        "cohere_api_key": "COHERE_API_KEY",
    }
    has_secrets_file = any(
        p.exists()
        for p in (
            Path.home() / ".streamlit" / "secrets.toml",
            Path(__file__).resolve().parent / ".streamlit" / "secrets.toml",
        )
    )
    for key, env_name in env_fallbacks.items():
        if not saved.get(key) and os.getenv(env_name):
            saved[key] = os.getenv(env_name, "")
        if not saved.get(key) and has_secrets_file:
            try:
                if env_name in st.secrets:
                    saved[key] = str(st.secrets[env_name])
            except Exception:
                pass
    return saved


def save_persisted_settings():
    """Persist current provider, API keys, and model settings when changed."""
    payload = {k: st.session_state[k] for k in PERSISTED_KEYS if k in st.session_state}
    try:
        if USER_SETTINGS_PATH.exists():
            existing = json.loads(USER_SETTINGS_PATH.read_text(encoding="utf-8"))
            if existing == payload:
                return
        USER_SETTINGS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception:
        pass


def init_session_state():
    """Initialize all persistent session state keys from saved local settings."""
    saved = load_persisted_settings()
    defaults = {
        "provider_label": saved.get("provider_label", list_LLM_providers[0]),
        "LLM_provider": saved.get("LLM_provider", "Google"),
        "selected_model": saved.get(
            "selected_model", PROVIDER_INFO[list_LLM_providers[0]]["models"][0]
        ),
        "openai_api_key": saved.get("openai_api_key", ""),
        "google_api_key": saved.get("google_api_key", ""),
        "cohere_api_key": saved.get("cohere_api_key", ""),
        "hf_api_key": saved.get("hf_api_key", ""),
        "temperature": float(saved.get("temperature", 0.5)),
        "top_p": float(saved.get("top_p", 0.95)),
        "assistant_language": saved.get("assistant_language", "english"),
        "retriever_type": saved.get("retriever_type", list_retriever_types[0]),
        "vector_store_name": "",
        "active_store_name": "",
        "active_files": [],
        "error_message": "",
        "success_message": "",
        "chat_error": "",
        "nav_page": "Home",
        "kb_view_mode": "list",
        "pending_prompt": "",
        "chain": None,
        "memory": None,
        "vector_store": None,
        "retriever": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    active_models = PROVIDER_INFO.get(st.session_state.provider_label, {}).get("models", [])
    if active_models and st.session_state.selected_model not in active_models:
        st.session_state.selected_model = active_models[0]

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": dict_welcome_message[st.session_state.assistant_language],
                "time": "Just now",
                "sources": [],
            }
        ]


init_session_state()

####################################################################
#            Custom CSS (Clean Notion/Linear 3-Pane Workspace)
####################################################################
CUSTOM_CSS = """
<style>
html, body, [class*="css"] {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
}

/* Clean app background & compact padding */
.stApp {
    background-color: #FFFFFF;
}
.block-container {
    padding-top: 0.9rem !important;
    padding-bottom: 0.25rem !important;
    padding-left: 1.5rem !important;
    padding-right: 1.5rem !important;
    max-width: 100% !important;
}
[data-testid="stAppViewContainer"] > .main [data-testid="stVerticalBlock"] {
    gap: 0.45rem !important;
}
div[data-testid="stForm"] {
    padding: 0.4rem 0.55rem !important;
    border-radius: 10px !important;
}
header[data-testid="stHeader"] {
    background: transparent !important;
    height: 2rem !important;
}
.stDeployButton,
#MainMenu,
footer {
    display: none !important;
    visibility: hidden !important;
}

/* Sidebar styling & open/close toggle buttons */
section[data-testid="stSidebar"] {
    background-color: #F8F9FA !important;
    border-right: 1px solid #E5E7EB !important;
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 0.5rem !important;
    padding-left: 1rem !important;
    padding-right: 1rem !important;
}
section[data-testid="stSidebar"] button[kind="header"],
section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button {
    opacity: 1 !important;
    visibility: visible !important;
    background: #FFFFFF !important;
    border: 1px solid #E5E7EB !important;
    border-radius: 8px !important;
    color: #373A47 !important;
}
section[data-testid="stSidebar"] button[kind="header"]:hover,
section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button:hover {
    background: #F3F4F6 !important;
    border-color: #D1D5DB !important;
}
div[data-testid="collapsedControl"] {
    visibility: visible !important;
    opacity: 1 !important;
    position: fixed !important;
    top: 0.75rem !important;
    left: 0.75rem !important;
    z-index: 999999 !important;
    background: #FFFFFF !important;
    border: 1px solid #E5E7EB !important;
    border-radius: 8px !important;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08) !important;
}
div[data-testid="collapsedControl"] button {
    color: #373A47 !important;
}

.profile-card {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 8px 10px;
    border-radius: 10px;
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    margin-bottom: 16px;
}
.profile-left {
    display: flex;
    align-items: center;
    gap: 10px;
}
.profile-avatar {
    width: 30px;
    height: 30px;
    border-radius: 8px;
    background: linear-gradient(135deg, #373A47, #5B6073);
    color: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 600;
    font-size: 13px;
}
.profile-name {
    font-size: 13.5px;
    font-weight: 600;
    color: #111827;
    line-height: 1.2;
}
.profile-sub {
    font-size: 11px;
    color: #6B7280;
}

.sidebar-section-label {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.06em;
    color: #9CA3AF;
    text-transform: uppercase;
    margin: 14px 0 6px 4px;
}

/* Primary & Secondary Buttons */
div.stButton > button[kind="primary"],
div.stFormSubmitButton > button {
    background-color: #373A47 !important;
    color: #FFFFFF !important;
    border: 1px solid #373A47 !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
    font-size: 13px !important;
    padding: 0.42rem 0.9rem !important;
    transition: all 0.15s ease !important;
}
div.stButton > button[kind="primary"]:hover,
div.stFormSubmitButton > button:hover {
    background-color: #262933 !important;
    border-color: #262933 !important;
}
div.stButton > button[kind="secondary"] {
    background-color: #FFFFFF !important;
    color: #374151 !important;
    border: 1px solid #E5E7EB !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
    font-size: 13px !important;
    padding: 0.42rem 0.85rem !important;
    transition: all 0.15s ease !important;
}
div.stButton > button[kind="secondary"]:hover {
    background-color: #F3F4F6 !important;
    border-color: #D1D5DB !important;
}

/* Sidebar nav buttons alignment */
section[data-testid="stSidebar"] div.stButton > button {
    justify-content: flex-start !important;
    text-align: left !important;
    padding: 0.45rem 0.75rem !important;
    box-shadow: none !important;
    white-space: nowrap !important;
    overflow: hidden !important;
}
section[data-testid="stSidebar"] div.stButton > button p {
    white-space: nowrap !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
    margin: 0 !important;
}
section[data-testid="stSidebar"] div.stButton > button[kind="secondary"] {
    background-color: transparent !important;
    border-color: transparent !important;
    color: #4B5563 !important;
}
section[data-testid="stSidebar"] div.stButton > button[kind="secondary"]:hover {
    background-color: #ECEEF2 !important;
    color: #111827 !important;
}

/* Styled File Uploader dropzone matching reference */
div[data-testid="stFileUploader"] {
    margin-top: 6px !important;
}
div[data-testid="stFileUploader"] section {
    background-color: #FAFAFB !important;
    border: 1.5px dashed #CBD5E1 !important;
    border-radius: 12px !important;
    padding: 0.65rem 0.9rem !important;
    transition: border-color 0.2s ease, background-color 0.2s ease;
}
div[data-testid="stFileUploader"] section:hover {
    border-color: #6B7280 !important;
    background-color: #F3F4F6 !important;
}
div[data-testid="stFileUploader"] label {
    display: none !important;
}

/* Pane Headers & Breadcrumbs */
.pane-title {
    font-size: 16px;
    font-weight: 600;
    color: #111827;
    margin-bottom: 6px;
    padding-bottom: 2px;
}
.kb-scroll-area {
    max-height: calc(100vh - 285px);
    overflow-y: auto;
    padding-right: 2px;
}
.breadcrumb-row {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 13.5px;
    color: #6B7280;
    margin: 4px 0 8px 0;
}
.breadcrumb-current {
    color: #111827;
    font-weight: 600;
}

/* Knowledge Base Table */
.kb-table-header {
    display: grid;
    grid-template-columns: 2.2fr 1fr 0.9fr 0.8fr;
    padding: 8px 14px;
    font-size: 11px;
    font-weight: 600;
    color: #9CA3AF;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    border-bottom: 1px solid #F3F4F6;
}
.kb-row {
    display: grid;
    grid-template-columns: 2.2fr 1fr 0.9fr 0.8fr;
    align-items: center;
    padding: 11px 14px;
    margin-top: 6px;
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 10px;
    font-size: 13px;
    color: #1F2937;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}
.kb-row:hover {
    border-color: #CBD5E1;
    box-shadow: 0 2px 6px rgba(17, 24, 39, 0.04);
}
.kb-file-cell {
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 500;
    color: #111827;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}
.kb-file-icon {
    width: 28px;
    height: 28px;
    border-radius: 7px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 12px;
    font-weight: 700;
    flex-shrink: 0;
}
.icon-pdf { background: #EFF6FF; color: #2563EB; }
.icon-md { background: #FFF7ED; color: #EA580C; }
.icon-csv { background: #ECFDF5; color: #059669; }
.icon-doc { background: #EEF2FF; color: #4F46E5; }

.kb-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px;
    margin-top: 8px;
}
.kb-card {
    padding: 12px 14px;
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 10px;
    transition: border-color 0.15s ease;
}
.kb-card:hover {
    border-color: #CBD5E1;
}
.kb-card-meta {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-top: 10px;
    font-size: 12px;
    color: #6B7280;
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 500;
    width: fit-content;
}
.pill-indexed { background: #DCFCE7; color: #15803D; }
.pill-pending { background: #FEF3C7; color: #B45309; }
.pill-empty { background: #F3F4F6; color: #6B7280; }

/* AI Assistant Right Pane */
.assistant-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 9px 14px;
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 12px;
    margin-bottom: 6px;
}
.assistant-identity {
    display: flex;
    align-items: center;
    gap: 11px;
}
.assistant-avatar-lg {
    width: 34px;
    height: 34px;
    border-radius: 50%;
    background: #373A47;
    color: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 15px;
}
.assistant-name {
    font-size: 14.5px;
    font-weight: 600;
    color: #111827;
    line-height: 1.2;
}
.status-live {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 11.5px;
    font-weight: 500;
    color: #16A34A;
}
.status-standby {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 11.5px;
    font-weight: 500;
    color: #D97706;
}
.status-dot-green {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #22C55E;
    display: inline-block;
}
.status-dot-amber {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #F59E0B;
    display: inline-block;
}

.chat-feed {
    background: #FFFFFF;
    border-left: 1px solid #E5E7EB;
    border-right: 1px solid #E5E7EB;
    padding: 12px 14px 6px 14px;
    margin-top: 6px;
    height: calc(100vh - 275px);
    min-height: 240px;
    max-height: calc(100vh - 255px);
    overflow-y: auto;
}

/* Chat message rows */
.msg-row-assistant {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    margin-bottom: 16px;
}
.msg-avatar-bot {
    width: 28px;
    height: 28px;
    border-radius: 50%;
    background: #EEF2FF;
    color: #4F46E5;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 13px;
    flex-shrink: 0;
    margin-top: 2px;
}
.msg-bubble-assistant {
    background: #F9FAFB;
    border: 1px solid #E5E7EB;
    border-radius: 12px;
    padding: 11px 14px;
    font-size: 13.5px;
    line-height: 1.55;
    color: #1F2937;
    max-width: 90%;
}
.msg-bubble-assistant p { margin: 0 0 6px 0; }
.msg-bubble-assistant p:last-child { margin-bottom: 0; }
.msg-bubble-assistant ul, .msg-bubble-assistant ol { margin: 4px 0 6px 18px; padding: 0; }
.msg-bubble-assistant code {
    background: #EFF6FF;
    color: #2563EB;
    font-weight: 500;
    padding: 1px 6px;
    border-radius: 5px;
    font-size: 12.5px;
}

.msg-row-user {
    display: flex;
    align-items: flex-end;
    justify-content: flex-end;
    gap: 9px;
    margin-bottom: 16px;
}
.msg-bubble-user {
    background: #373A47;
    color: #FFFFFF;
    border-radius: 12px;
    padding: 10px 14px;
    font-size: 13.5px;
    line-height: 1.45;
    max-width: 82%;
}
.msg-avatar-user {
    width: 28px;
    height: 28px;
    border-radius: 50%;
    background: linear-gradient(135deg, #6366F1, #8B5CF6);
    color: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 12px;
    font-weight: 600;
    flex-shrink: 0;
}
.msg-time {
    font-size: 11px;
    color: #9CA3AF;
    margin-top: 4px;
}

.chat-disclaimer {
    text-align: center;
    font-size: 11px;
    color: #9CA3AF;
    margin-top: 4px;
}

.tag-row {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    padding: 4px 2px;
}
.tag-chip {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 11.5px;
    color: #4B5563;
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 999px;
    padding: 3px 9px;
}

.source-doc-card {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 8px 11px;
    margin-bottom: 8px;
    font-size: 12.5px;
}
.source-doc-title {
    color: #2563EB;
    font-weight: 600;
    margin-bottom: 4px;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

####################################################################
#        Helper Utilities (Vectorstores, Metadata, Formatting)
####################################################################


def format_size(num_bytes):
    """Format byte size into human-readable KB or MB string."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.1f} MB"


def file_badge_meta(filename):
    """Return CSS class and short label for a filename extension."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return "icon-pdf", "PDF"
    if ext in (".md", ".txt"):
        return "icon-md", ext.lstrip(".").upper()
    if ext == ".csv":
        return "icon-csv", "CSV"
    return "icon-doc", "DOC"


def get_store_embedding_count(store_path):
    """Return number of indexed embeddings in a Chroma store directory."""
    db_file = Path(store_path) / "chroma.sqlite3"
    if not db_file.exists():
        return 0
    try:
        conn = sqlite3.connect(str(db_file))
        count = conn.execute("SELECT count(*) FROM embeddings").fetchone()[0]
        conn.close()
        return int(count)
    except Exception:
        return 0


def read_store_metadata(store_path):
    """Read optional metadata.json stored alongside a Chroma vectorstore."""
    meta_file = Path(store_path) / "metadata.json"
    if meta_file.exists():
        try:
            return json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def write_store_metadata(store_path, files_meta):
    """Save file and provider metadata for a created Chroma vectorstore."""
    meta_file = Path(store_path) / "metadata.json"
    payload = {
        "provider": st.session_state.LLM_provider,
        "model": st.session_state.selected_model,
        "retriever_type": st.session_state.retriever_type,
        "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "files": files_meta,
    }
    try:
        meta_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception:
        pass


def list_saved_stores():
    """Return metadata dicts for all directories in LOCAL_VECTOR_STORE_DIR."""
    stores = []
    if not LOCAL_VECTOR_STORE_DIR.exists():
        return stores
    for entry in sorted(LOCAL_VECTOR_STORE_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if entry.is_dir():
            count = get_store_embedding_count(entry)
            meta = read_store_metadata(entry)
            stores.append(
                {
                    "name": entry.name,
                    "path": str(entry),
                    "embeddings": count,
                    "meta": meta,
                }
            )
    return stores


def has_active_api_key():
    """Return True if the currently selected LLM provider has an API key."""
    provider = st.session_state.LLM_provider
    if provider == "Google":
        return bool(st.session_state.google_api_key)
    if provider == "OpenAI":
        return bool(st.session_state.openai_api_key)
    if provider == "HuggingFace":
        return bool(st.session_state.hf_api_key)
    return False


def validate_inputs(require_files=False):
    """Validate API keys and optional upload field; return formatted warning or ''."""
    errors = []
    if not has_active_api_key():
        errors.append(f"insert your {st.session_state.LLM_provider} API key")
    if (
        st.session_state.retriever_type == list_retriever_types[2]
        and not st.session_state.cohere_api_key
    ):
        errors.append("insert your Cohere API key")
    if require_files and not st.session_state.get("uploaded_file_list"):
        errors.append("select documents to upload")

    if len(errors) == 1:
        return "Please " + errors[0] + "."
    if len(errors) > 1:
        return "Please " + ", ".join(errors[:-1]) + ", and " + errors[-1] + "."
    return ""


def auto_store_name(uploaded_files):
    """Generate a clean filesystem-safe vectorstore name from uploaded files."""
    first_stem = Path(uploaded_files[0].name).stem if uploaded_files else "documents"
    clean_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", first_stem).strip("_") or "documents"
    clean_stem = clean_stem[:32]
    candidate = clean_stem
    if (LOCAL_VECTOR_STORE_DIR / candidate).exists():
        suffix = datetime.datetime.now().strftime("%H%M%S")
        candidate = f"{clean_stem}_{suffix}"
    return candidate


####################################################################
#        Process documents and create vectorstore (Chroma dB)
####################################################################
def delte_temp_files():
    """delete files from the './data/tmp' folder"""
    files = glob.glob(TMP_DIR.as_posix() + "/*")
    for f in files:
        try:
            os.remove(f)
        except Exception:
            pass


def langchain_document_loader():
    """Create document loaders for PDF, TXT, MD, CSV, and DOCX files."""
    documents = []

    txt_loader = DirectoryLoader(
        TMP_DIR.as_posix(),
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf8"},
        show_progress=True,
    )
    documents.extend(txt_loader.load())

    md_loader = DirectoryLoader(
        TMP_DIR.as_posix(),
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf8"},
        show_progress=True,
    )
    documents.extend(md_loader.load())

    pdf_loader = DirectoryLoader(
        TMP_DIR.as_posix(), glob="**/*.pdf", loader_cls=PyPDFLoader, show_progress=True
    )
    documents.extend(pdf_loader.load())

    csv_loader = DirectoryLoader(
        TMP_DIR.as_posix(),
        glob="**/*.csv",
        loader_cls=CSVLoader,
        show_progress=True,
        loader_kwargs={"encoding": "utf8"},
    )
    documents.extend(csv_loader.load())

    doc_loader = DirectoryLoader(
        TMP_DIR.as_posix(),
        glob="**/*.docx",
        loader_cls=Docx2txtLoader,
        show_progress=True,
    )
    documents.extend(doc_loader.load())
    return documents


def split_documents_to_chunks(documents):
    """Split documents to chunks using RecursiveCharacterTextSplitter."""
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1600, chunk_overlap=200)
    return text_splitter.split_documents(documents)


def select_embeddings_model():
    """Select embeddings model for the active LLM provider."""
    if st.session_state.LLM_provider == "OpenAI":
        return OpenAIEmbeddings(api_key=st.session_state.openai_api_key)
    if st.session_state.LLM_provider == "Google":
        return GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=st.session_state.google_api_key,
            transport="rest",
        )
    if st.session_state.LLM_provider == "HuggingFace":
        return HuggingFaceInferenceAPIEmbeddings(
            api_key=st.session_state.hf_api_key, model_name="thenlper/gte-large"
        )
    return None


def Vectorstore_backed_retriever(
    vectorstore, search_type="similarity", k=4, score_threshold=None
):
    """Create a vectorstore-backed retriever."""
    search_kwargs = {}
    if k is not None:
        search_kwargs["k"] = k
    if score_threshold is not None:
        search_kwargs["score_threshold"] = score_threshold
    return vectorstore.as_retriever(
        search_type=search_type, search_kwargs=search_kwargs
    )


def create_compression_retriever(
    embeddings, base_retriever, chunk_size=500, k=16, similarity_threshold=None
):
    """Build a ContextualCompressionRetriever."""
    splitter = CharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=0, separator=". "
    )
    redundant_filter = EmbeddingsRedundantFilter(embeddings=embeddings)
    relevant_filter = EmbeddingsFilter(
        embeddings=embeddings, k=k, similarity_threshold=similarity_threshold
    )
    reordering = LongContextReorder()
    pipeline_compressor = DocumentCompressorPipeline(
        transformers=[splitter, redundant_filter, relevant_filter, reordering]
    )
    return ContextualCompressionRetriever(
        base_compressor=pipeline_compressor, base_retriever=base_retriever
    )


def CohereRerank_retriever(
    base_retriever, cohere_api_key, cohere_model="rerank-multilingual-v2.0", top_n=10
):
    """Build a ContextualCompressionRetriever using CohereRerank."""
    compressor = CohereRerank(
        cohere_api_key=cohere_api_key, model=cohere_model, top_n=top_n
    )
    return ContextualCompressionRetriever(
        base_compressor=compressor, base_retriever=base_retriever
    )


def create_retriever(
    vector_store,
    embeddings,
    retriever_type="Vectorstore backed retriever",
    base_retriever_search_type="similarity",
    base_retriever_k=16,
    compression_retriever_k=20,
    cohere_api_key="",
    cohere_model="rerank-multilingual-v2.0",
    cohere_top_n=10,
):
    """Create the configured retriever wrapping the Chroma vector store."""
    base_retriever = Vectorstore_backed_retriever(
        vectorstore=vector_store,
        search_type=base_retriever_search_type,
        k=base_retriever_k,
        score_threshold=None,
    )

    if retriever_type == "Vectorstore backed retriever":
        return base_retriever
    if retriever_type == "Contextual compression":
        return create_compression_retriever(
            embeddings=embeddings,
            base_retriever=base_retriever,
            k=compression_retriever_k,
        )
    if retriever_type == "Cohere reranker":
        return CohereRerank_retriever(
            base_retriever=base_retriever,
            cohere_api_key=cohere_api_key,
            cohere_model=cohere_model,
            top_n=cohere_top_n,
        )
    return base_retriever


def create_memory(model_name="gpt-3.5-turbo", memory_max_token=None):
    """Create conversation memory for the retrieval chain."""
    if model_name == "gpt-3.5-turbo":
        if memory_max_token is None:
            memory_max_token = 1024
        return ConversationSummaryBufferMemory(
            max_token_limit=memory_max_token,
            llm=ChatOpenAI(
                model_name="gpt-3.5-turbo",
                openai_api_key=st.session_state.openai_api_key,
                temperature=0.1,
            ),
            return_messages=True,
            memory_key="chat_history",
            output_key="answer",
            input_key="question",
        )
    return ConversationBufferMemory(
        return_messages=True,
        memory_key="chat_history",
        output_key="answer",
        input_key="question",
    )


def answer_template(language="english"):
    """Build prompt template enforcing context-grounded answers with natural greetings."""
    return f"""You are DocuMind AI, a helpful assistant.
- If the user's message is a greeting, pleasantry, or casual remark (such as "hi", "hello", "thanks"), respond warmly and naturally without needing document context.
- If the user greets you and also asks a question, greet them politely and answer the question using only the context below.
- For all factual or document questions, answer using only the following context (delimited by <context></context>). If the answer is not present in the context, state clearly that it is not in the provided documents rather than guessing.
Your answer must be in the language at the end.

<context>
{{chat_history}}

{{context}}
</context>

Question: {{question}}

Language: {language}.
"""


def _build_llm(temperature, top_p=None):
    """Instantiate the configured chat/completion LLM for the active provider."""
    if st.session_state.LLM_provider == "OpenAI":
        kwargs = {
            "api_key": st.session_state.openai_api_key,
            "model": st.session_state.selected_model,
            "temperature": temperature,
        }
        if top_p is not None:
            kwargs["model_kwargs"] = {"top_p": top_p}
        return ChatOpenAI(**kwargs)
    if st.session_state.LLM_provider == "Google":
        return ChatGoogleGenerativeAI(
            google_api_key=st.session_state.google_api_key,
            model=st.session_state.selected_model,
            temperature=temperature,
            convert_system_message_to_human=True,
            transport="rest",
        )
    return HuggingFaceHub(
        repo_id=st.session_state.selected_model,
        huggingfacehub_api_token=st.session_state.hf_api_key,
        model_kwargs={
            "temperature": temperature,
            "top_p": top_p if top_p is not None else 0.95,
            "do_sample": True,
            "max_new_tokens": 1024,
        },
    )


def create_ConversationalRetrievalChain(
    retriever,
    chain_type="stuff",
    language="english",
):
    """Create a ConversationalRetrievalChain with memory and dual LLM setup."""
    condense_question_prompt = PromptTemplate(
        input_variables=["chat_history", "question"],
        template="""Given the following conversation and a follow up question, 
rephrase the follow up question to be a standalone question, in its original language.\n\n
Chat History:\n{chat_history}\n
Follow Up Input: {question}\n
Standalone question:""",
    )
    answer_prompt = ChatPromptTemplate.from_template(answer_template(language=language))
    memory = create_memory(st.session_state.selected_model)

    standalone_query_generation_llm = _build_llm(temperature=0.1, top_p=0.95)
    response_generation_llm = _build_llm(
        temperature=st.session_state.temperature,
        top_p=st.session_state.top_p,
    )

    chain = ConversationalRetrievalChain.from_llm(
        condense_question_prompt=condense_question_prompt,
        combine_docs_chain_kwargs={"prompt": answer_prompt},
        condense_question_llm=standalone_query_generation_llm,
        llm=response_generation_llm,
        memory=memory,
        retriever=retriever,
        chain_type=chain_type,
        verbose=False,
        return_source_documents=True,
    )
    return chain, memory


def clear_chat_history(indexed_names=None):
    """Reset chat messages and LangChain memory."""
    welcome = dict_welcome_message[st.session_state.assistant_language]
    if indexed_names:
        file_list = ", ".join(indexed_names[:3])
        welcome = f"Hello! I'm ready to answer questions about your knowledge base. I have indexed `{file_list}`."
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": welcome,
            "time": "Just now",
            "sources": [],
        }
    ]
    try:
        if st.session_state.memory is not None:
            st.session_state.memory.clear()
    except Exception:
        pass


def build_chain_from_store(vector_store, embeddings, store_name, files_meta=None):
    """Create retriever + ConversationalRetrievalChain from a Chroma store."""
    st.session_state.vector_store = vector_store
    fast_mode = st.session_state.retriever_type == list_retriever_types[0]
    st.session_state.retriever = create_retriever(
        vector_store=vector_store,
        embeddings=embeddings,
        retriever_type=st.session_state.retriever_type,
        base_retriever_search_type="similarity",
        base_retriever_k=4 if fast_mode else 16,
        compression_retriever_k=10,
        cohere_api_key=st.session_state.cohere_api_key,
        cohere_model="rerank-multilingual-v2.0",
        cohere_top_n=6,
    )
    st.session_state.chain, st.session_state.memory = create_ConversationalRetrievalChain(
        retriever=st.session_state.retriever,
        chain_type="stuff",
        language=st.session_state.assistant_language,
    )
    st.session_state.active_store_name = store_name
    if files_meta is not None:
        st.session_state.active_files = files_meta
    names = [f["name"] for f in (files_meta or [])]
    clear_chat_history(indexed_names=names or [store_name])


def chain_RAG_blocks():
    """Ingest uploaded documents, create Chroma vectorstore, retriever, and chain."""
    validation_error = validate_inputs(require_files=True)
    if validation_error:
        st.session_state.error_message = validation_error
        st.session_state.success_message = ""
        return

    st.session_state.error_message = ""
    st.session_state.success_message = ""
    st.session_state.chat_error = ""
    store_name = auto_store_name(st.session_state.uploaded_file_list)
    st.session_state.vector_store_name = store_name

    with st.spinner("Indexing documents..."):
        try:
            delte_temp_files()
            files_meta = []
            for uploaded_file in st.session_state.uploaded_file_list:
                temp_file_path = os.path.join(TMP_DIR.as_posix(), uploaded_file.name)
                raw_bytes = uploaded_file.getvalue()
                with open(temp_file_path, "wb") as temp_file:
                    temp_file.write(raw_bytes)
                files_meta.append(
                    {
                        "name": uploaded_file.name,
                        "size": len(raw_bytes),
                        "added": "Today",
                        "status": "Indexed",
                    }
                )

            documents = langchain_document_loader()
            chunks = split_documents_to_chunks(documents)
            if not chunks:
                st.session_state.error_message = (
                    "No readable text was extracted from the uploaded documents."
                )
                return

            embeddings = select_embeddings_model()
            persist_directory = (LOCAL_VECTOR_STORE_DIR / store_name).as_posix()

            vector_store = Chroma.from_documents(
                documents=chunks,
                embedding=embeddings,
                persist_directory=persist_directory,
            )
            write_store_metadata(persist_directory, files_meta)
            build_chain_from_store(vector_store, embeddings, store_name, files_meta)
            st.session_state.success_message = f"Knowledge base **{store_name}** is ready."
        except Exception as e:
            st.session_state.error_message = str(e)
            st.session_state.success_message = ""


def load_saved_vectorstore(store_info):
    """Load an existing Chroma vectorstore directory and initialize the RAG chain."""
    validation_error = validate_inputs(require_files=False)
    if validation_error:
        st.session_state.error_message = validation_error
        st.session_state.success_message = ""
        return

    if store_info["embeddings"] == 0:
        st.session_state.error_message = (
            f"Vectorstore '{store_info['name']}' contains 0 embeddings. Please delete it and re-index."
        )
        st.session_state.success_message = ""
        return

    st.session_state.error_message = ""
    st.session_state.success_message = ""
    with st.spinner(f"Loading '{store_info['name']}'..."):
        try:
            embeddings = select_embeddings_model()
            vector_store = Chroma(
                embedding_function=embeddings,
                persist_directory=store_info["path"],
            )
            saved_files = store_info["meta"].get("files", [])
            if not saved_files:
                saved_files = [
                    {
                        "name": store_info["name"],
                        "size": 0,
                        "added": store_info["meta"].get("created_at", "Saved"),
                        "status": "Indexed",
                    }
                ]
            build_chain_from_store(
                vector_store, embeddings, store_info["name"], saved_files
            )
            st.session_state.success_message = f"Loaded **{store_info['name']}**."
        except Exception as e:
            st.session_state.error_message = str(e)
            st.session_state.success_message = ""


def _coerce_message_text(content):
    """Normalize string or structured list-of-blocks LLM responses into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "thinking":
                    continue
                text_val = item.get("text")
                if isinstance(text_val, str):
                    parts.append(text_val)
        return "\n".join(p for p in parts if p).strip()
    return "" if content is None else str(content)


_SMALL_TALK_PHRASE = (
    r"(?:hi+|hello+|hey+|heya|hiya|yo|namaste|greetings|"
    r"good\s+(?:morning|afternoon|evening|night)|morning|"
    r"(?:hi|hello|hey)\s+there|"
    r"how\s+(?:are\s+you|are\s+u|r\s+u|is\s+it\s+going|do\s+you\s+do)|how's\s+it\s+going|"
    r"what'?s\s+up|sup|"
    r"thanks(?:\s+a\s+lot)?|thank\s+you(?:\s+so\s+much)?|thx|ty|"
    r"bye+|goodbye|see\s+(?:you|ya)|take\s+care|"
    r"ok(?:ay)?|cool|nice|great|awesome|got\s+it|"
    r"who\s+are\s+you|what\s+can\s+you\s+do)"
)
_SMALL_TALK_RE = re.compile(rf"^{_SMALL_TALK_PHRASE}(?:\s+{_SMALL_TALK_PHRASE})?$")


def _is_small_talk(prompt):
    """Return True for pure greetings/pleasantries that should skip vector retrieval."""
    cleaned = re.sub(r"[^\w\s']", " ", (prompt or "").lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return bool(cleaned and _SMALL_TALK_RE.match(cleaned))


def _invoke_small_talk(prompt):
    """Reply conversationally using the active LLM without querying Chroma."""
    llm = _build_llm(
        temperature=st.session_state.temperature,
        top_p=st.session_state.top_p,
    )
    active_store = st.session_state.get("active_store_name")
    store_hint = (
        f"The user currently has the knowledge base '{active_store}' loaded and ready for document questions."
        if active_store
        else "No document knowledge base is loaded yet, so invite them to upload or load one when ready."
    )
    direct_prompt = (
        f"You are DocuMind AI, a friendly document assistant. "
        f"Reply naturally and concisely to the user's greeting or casual message in {st.session_state.assistant_language}. "
        f"{store_hint}\n\nUser: {prompt}\nAssistant:"
    )
    raw = llm.invoke(direct_prompt)
    content = raw.content if hasattr(raw, "content") else raw
    return _coerce_message_text(content)


def _invoke_chain(prompt):
    """Route small talk directly to the LLM and factual queries through RAG."""
    try:
        if _is_small_talk(prompt):
            answer = _invoke_small_talk(prompt)
            sources = []
        else:
            response = st.session_state.chain.invoke({"question": prompt})
            answer = _coerce_message_text(response.get("answer", ""))
            if st.session_state.LLM_provider == "HuggingFace":
                marker = "\nAnswer: "
                if marker in answer:
                    answer = answer[answer.find(marker) + len(marker) :]

            sources = []
            for doc in response.get("source_documents", []):
                src_name = Path(str(doc.metadata.get("source", "Document"))).name
                page = doc.metadata.get("page")
                sources.append(
                    {
                        "source": src_name,
                        "page": str(page + 1) if isinstance(page, int) else (str(page) if page is not None else ""),
                        "excerpt": doc.page_content.strip(),
                    }
                )

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "time": "Just now",
                "sources": sources,
            }
        )
    except Exception as e:
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": f"**Error:** {e}",
                "time": "Just now",
                "sources": [],
            }
        )


def _build_chat_feed_html():
    """Build the full HTML string for all messages in the chat feed."""
    chat_html = ['<div id="rag-chat-feed" class="chat-feed" style="border-top:1px solid #E5E7EB;border-radius:12px 12px 0 0;">']
    for msg in st.session_state.messages:
        t_lbl = html.escape(msg.get("time", "Just now"))
        msg_text = _coerce_message_text(msg.get("content", ""))
        if msg["role"] == "assistant":
            rendered_body = MD_RENDERER.render(msg_text).strip()
            chat_html.append(
                f'<div class="msg-row-assistant">'
                f'<div class="msg-avatar-bot">✦</div>'
                f'<div style="flex:1;min-width:0;">'
                f'<div class="msg-bubble-assistant">{rendered_body}</div>'
                f'<div class="msg-time">{t_lbl}</div>'
                f"</div></div>"
            )
        else:
            escaped_q = html.escape(msg_text).replace("\n", "<br>")
            chat_html.append(
                f'<div class="msg-row-user">'
                f'<div style="text-align:right;max-width:85%;">'
                f'<div class="msg-bubble-user" style="max-width:100%;display:inline-block;text-align:left;">{escaped_q}</div>'
                f'<div class="msg-time">{t_lbl}</div>'
                f'</div><div class="msg-avatar-user">U</div></div>'
            )
    chat_html.append("</div>")
    return "".join(chat_html)


####################################################################
#                    UI Components (3-Pane Workspace)
####################################################################


def render_provider_settings(compact=False):
    """Render LLM provider, API key, model parameters, language, and retriever controls."""
    provider_label = st.radio(
        "LLM Provider",
        list_LLM_providers,
        index=list_LLM_providers.index(st.session_state.provider_label),
        key="ui_provider_radio" if not compact else "sb_provider_radio",
        horizontal=not compact,
    )
    st.session_state.provider_label = provider_label
    cfg = PROVIDER_INFO[provider_label]
    st.session_state.LLM_provider = cfg["short"]

    if cfg["short"] == "Google":
        st.session_state.google_api_key = st.text_input(
            cfg["key_label"],
            value=st.session_state.google_api_key,
            type="password",
            placeholder="AIza...",
            key="ui_google_key" if not compact else "sb_google_key",
        )
    elif cfg["short"] == "OpenAI":
        st.session_state.openai_api_key = st.text_input(
            cfg["key_label"],
            value=st.session_state.openai_api_key,
            type="password",
            placeholder="sk-...",
            key="ui_openai_key" if not compact else "sb_openai_key",
        )
    else:
        st.session_state.hf_api_key = st.text_input(
            cfg["key_label"],
            value=st.session_state.hf_api_key,
            type="password",
            placeholder="hf_...",
            key="ui_hf_key" if not compact else "sb_hf_key",
        )

    models = cfg["models"]
    default_model_idx = (
        models.index(st.session_state.selected_model)
        if st.session_state.selected_model in models
        else 0
    )
    st.session_state.selected_model = st.selectbox(
        "Model",
        models,
        index=default_model_idx,
        key="ui_model_select" if not compact else "sb_model_select",
    )

    ret_labels = list(RETRIEVER_LABELS.keys())
    if st.session_state.selected_model == "gpt-3.5-turbo":
        ret_labels = ret_labels[:-1]
    current_label = RETRIEVER_LABELS_REV.get(st.session_state.retriever_type, ret_labels[0])
    default_ret_idx = ret_labels.index(current_label) if current_label in ret_labels else 0
    chosen_ret_label = st.selectbox(
        "Retrieval Mode",
        ret_labels,
        index=default_ret_idx,
        key="ui_retriever_select" if not compact else "sb_retriever_select",
    )
    st.session_state.retriever_type = RETRIEVER_LABELS[chosen_ret_label]

    if st.session_state.retriever_type == list_retriever_types[2]:
        st.session_state.cohere_api_key = st.text_input(
            "Cohere API Key - [Get an API key](https://dashboard.cohere.com/api-keys)",
            value=st.session_state.cohere_api_key,
            type="password",
            placeholder="Cohere API key",
            key="ui_cohere_key" if not compact else "sb_cohere_key",
        )

    lang_keys = list(dict_welcome_message.keys())
    lang_idx = (
        lang_keys.index(st.session_state.assistant_language)
        if st.session_state.assistant_language in lang_keys
        else 0
    )
    st.session_state.assistant_language = st.selectbox(
        "Assistant Language",
        lang_keys,
        index=lang_idx,
        key="ui_lang_select" if not compact else "sb_lang_select",
    )

    with st.expander("Advanced Parameters", expanded=False):
        col_t, col_p = st.columns(2)
        with col_t:
            st.session_state.temperature = st.slider(
                "Temperature",
                0.0,
                1.0,
                float(st.session_state.temperature),
                0.1,
                key="ui_temp" if not compact else "sb_temp",
            )
        with col_p:
            st.session_state.top_p = st.slider(
                "Top P",
                0.0,
                1.0,
                float(st.session_state.top_p),
                0.05,
                key="ui_topp" if not compact else "sb_topp",
            )

    save_persisted_settings()

    if not compact:
        st.button(
            "Clear Saved Keys",
            key="btn_clear_keys",
            type="secondary",
            on_click=_clear_saved_keys,
        )


def _clear_saved_keys():
    """Clear stored API keys from session state and local settings file."""
    for k in ("google_api_key", "openai_api_key", "hf_api_key", "cohere_api_key", "ui_google_key", "ui_openai_key", "ui_hf_key", "ui_cohere_key"):
        if k in st.session_state:
            st.session_state[k] = ""
    save_persisted_settings()


def _set_nav_page(page):
    """Switch active workspace navigation page."""
    st.session_state.nav_page = page


def _set_kb_view(mode):
    """Switch Knowledge Base view between 'list' and 'grid'."""
    st.session_state.kb_view_mode = mode


def _reset_chat():
    """Clear conversation history while keeping active indexed filenames."""
    names = [f["name"] for f in st.session_state.active_files]
    clear_chat_history(indexed_names=names or None)
    st.session_state.pending_prompt = ""
    st.session_state.chat_error = ""


def _queue_chat_prompt(prompt_text=None):
    """Queue a single chat prompt from form submit or starter chip without st.rerun."""
    text = (
        prompt_text
        if prompt_text is not None
        else st.session_state.get("chat_input_box", "")
    ).strip()
    if text:
        st.session_state.pending_prompt = text


def render_sidebar():
    """Render the left workspace navigation sidebar matching the reference UI."""
    with st.sidebar:
        st.markdown(
            '<div class="profile-card">'
            '<div class="profile-left">'
            '<div class="profile-avatar">✦</div>'
            '<div><div class="profile-name">DocuMind AI</div>'
            '<div class="profile-sub">Document Intelligence</div></div>'
            '</div>'
            '</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sidebar-section-label">Workspace</div>', unsafe_allow_html=True)
        st.button(
            "Home",
            key="nav_home",
            type="primary" if st.session_state.nav_page == "Home" else "secondary",
            use_container_width=True,
            on_click=_set_nav_page,
            args=("Home",),
        )

        st.button(
            "Knowledge Bases",
            key="nav_stores",
            type="primary" if st.session_state.nav_page == "Knowledge Stores" else "secondary",
            use_container_width=True,
            on_click=_set_nav_page,
            args=("Knowledge Stores",),
        )

        st.markdown('<div class="sidebar-section-label">Projects</div>', unsafe_allow_html=True)
        saved = list_saved_stores()
        valid_stores = [s for s in saved if s["embeddings"] > 0]
        if valid_stores:
            for s in valid_stores[:4]:
                is_active = st.session_state.active_store_name == s["name"]
                prefix = "●" if is_active else "○"
                short_name = s["name"][:20] + "…" if len(s["name"]) > 20 else s["name"]
                if st.button(
                    f"{prefix}  {short_name}",
                    key=f"sb_store_{s['name']}",
                    help=s["name"],
                    type="secondary",
                    use_container_width=True,
                ):
                    load_saved_vectorstore(s)
                    st.session_state.nav_page = "Home"
                    st.rerun()
        else:
            st.caption("No saved bases yet.")

        st.markdown("<div style='height:1.5rem;'></div>", unsafe_allow_html=True)
        st.button(
            "⚙  Settings",
            key="nav_settings",
            type="primary" if st.session_state.nav_page == "Settings" else "secondary",
            use_container_width=True,
            on_click=_set_nav_page,
            args=("Settings",),
        )


def render_knowledge_pane():
    """Render the center 'Upload Knowledge' and 'Knowledge Base' document pane."""
    st.markdown('<div class="pane-title">Upload Knowledge</div>', unsafe_allow_html=True)

    st.session_state.uploaded_file_list = st.file_uploader(
        label="Click to upload or drag and drop",
        accept_multiple_files=True,
        type=["pdf", "txt", "md", "docx", "csv"],
        label_visibility="collapsed",
        help="Supports PDF, TXT, MD, DOCX, and CSV files.",
    )

    if not has_active_api_key():
        key_c1, key_c2 = st.columns([3.2, 1.0], gap="small")
        with key_c1:
            st.warning(f"Add your {st.session_state.LLM_provider} API key in Settings to index or chat.")
        with key_c2:
            st.button(
                "Open Settings",
                key="btn_goto_settings",
                type="secondary",
                use_container_width=True,
                on_click=_set_nav_page,
                args=("Settings",),
            )

    # Breadcrumb + View Toggle + Add New row (matches reference design)
    bc_col, view_list_col, view_grid_col, add_col = st.columns(
        [2.5, 0.45, 0.45, 1.05], gap="small"
    )
    with bc_col:
        st.markdown(
            '<div class="breadcrumb-row"><span>Home</span><span>›</span><span class="breadcrumb-current">Knowledge Base</span></div>',
            unsafe_allow_html=True,
        )
    with view_list_col:
        st.button(
            "☰",
            key="view_list_btn",
            type="primary" if st.session_state.kb_view_mode == "list" else "secondary",
            use_container_width=True,
            help="List view",
            on_click=_set_kb_view,
            args=("list",),
        )
    with view_grid_col:
        st.button(
            "⊞",
            key="view_grid_btn",
            type="primary" if st.session_state.kb_view_mode == "grid" else "secondary",
            use_container_width=True,
            help="Grid view",
            on_click=_set_kb_view,
            args=("grid",),
        )
    with add_col:
        if st.button("+ Add New", type="primary", use_container_width=True, key="btn_add_new"):
            chain_RAG_blocks()

    if st.session_state.error_message:
        st.error(st.session_state.error_message)
    elif st.session_state.success_message:
        st.success(st.session_state.success_message)

    # Build unified document rows from queued uploads + currently indexed files
    rows = []
    indexed_lookup = {f["name"]: f for f in st.session_state.active_files}
    if st.session_state.uploaded_file_list:
        for f in st.session_state.uploaded_file_list:
            is_indexed = f.name in indexed_lookup and st.session_state.chain is not None
            rows.append(
                {
                    "name": f.name,
                    "status": "Indexed" if is_indexed else "Pending",
                    "added": "Today",
                    "size": format_size(f.size),
                }
            )
    elif st.session_state.active_files:
        for f in st.session_state.active_files:
            rows.append(
                {
                    "name": f["name"],
                    "status": f.get("status", "Indexed"),
                    "added": f.get("added", "Saved"),
                    "size": format_size(f["size"]) if f.get("size", 0) > 0 else "Chroma DB",
                }
            )

    if not rows:
        st.markdown(
            """
            <div class="kb-table-header">
                <span>File Name</span><span>Status</span><span>Added</span><span>Size</span>
            </div>
            <div style="padding:26px 14px;text-align:center;color:#9CA3AF;font-size:13px;border:1px dashed #E5E7EB;border-radius:10px;margin-top:8px;">
                Upload documents above and click <strong>＋ Add New</strong>, or load an existing store from the sidebar.
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif st.session_state.kb_view_mode == "list":
        html_parts = [
            '<div class="kb-table-header"><span>File Name</span><span>Status</span><span>Added</span><span>Size</span></div>',
            '<div class="kb-scroll-area">',
        ]
        for row in rows:
            icon_cls, ext_lbl = file_badge_meta(row["name"])
            pill_cls = "pill-indexed" if row["status"] == "Indexed" else "pill-pending"
            html_parts.append(
                f'<div class="kb-row">'
                f'<div class="kb-file-cell" title="{html.escape(row["name"])}">'
                f'<span class="kb-file-icon {icon_cls}">{ext_lbl}</span>'
                f'<span style="overflow:hidden;text-overflow:ellipsis;">{html.escape(row["name"])}</span>'
                f'</div>'
                f'<div><span class="status-pill {pill_cls}">{html.escape(row["status"])}</span></div>'
                f'<div style="color:#6B7280;">{html.escape(row["added"])}</div>'
                f'<div style="color:#6B7280;">{html.escape(row["size"])}</div>'
                f'</div>'
            )
        html_parts.append("</div>")
        st.markdown("".join(html_parts), unsafe_allow_html=True)
    else:
        cards = ['<div class="kb-scroll-area"><div class="kb-grid">']
        for row in rows:
            icon_cls, ext_lbl = file_badge_meta(row["name"])
            pill_cls = "pill-indexed" if row["status"] == "Indexed" else "pill-pending"
            cards.append(
                f'<div class="kb-card">'
                f'<div class="kb-file-cell" title="{html.escape(row["name"])}">'
                f'<span class="kb-file-icon {icon_cls}">{ext_lbl}</span>'
                f'<span style="overflow:hidden;text-overflow:ellipsis;">{html.escape(row["name"])}</span>'
                f'</div>'
                f'<div class="kb-card-meta">'
                f'<span class="status-pill {pill_cls}">{html.escape(row["status"])}</span>'
                f'<span>{html.escape(row["size"])}</span>'
                f'</div></div>'
            )
        cards.append("</div></div>")
        st.markdown("".join(cards), unsafe_allow_html=True)


def render_assistant_pane():
    """Render the right 'AI Assistant' chat pane matching the reference UI."""
    is_active = st.session_state.chain is not None
    status_html = (
        '<span class="status-live"><span class="status-dot-green"></span> RAG Active</span>'
        if is_active
        else '<span class="status-standby"><span class="status-dot-amber"></span> Ready</span>'
    )

    hdr_left, hdr_right = st.columns([4.4, 1.1], gap="small")
    with hdr_left:
        st.markdown(
            f'<div class="assistant-header">'
            f'<div class="assistant-identity">'
            f'<div class="assistant-avatar-lg">✦</div>'
            f'<div><div class="assistant-name">AI Assistant</div>{status_html}</div>'
            f"</div></div>",
            unsafe_allow_html=True,
        )
    with hdr_right:
        st.markdown('<div style="padding-top:4px;"></div>', unsafe_allow_html=True)
        st.button(
            "New",
            key="btn_new_chat",
            help="New chat",
            use_container_width=True,
            on_click=_reset_chat,
        )

    chat_slot = st.empty()
    status_slot = st.empty()

    # Render chat immediately, and if a prompt is queued, show the user message inside the feed while thinking
    if st.session_state.pending_prompt:
        queued = st.session_state.pending_prompt
        st.session_state.pending_prompt = ""
        if not has_active_api_key():
            st.session_state.chat_error = (
                f"Please add your {st.session_state.LLM_provider} API key in Settings to chat."
            )
            chat_slot.markdown(_build_chat_feed_html(), unsafe_allow_html=True)
        elif st.session_state.chain is None and not _is_small_talk(queued):
            st.session_state.chat_error = (
                "Please upload a document and click + Add New before chatting."
            )
            chat_slot.markdown(_build_chat_feed_html(), unsafe_allow_html=True)
        else:
            st.session_state.chat_error = ""
            now_str = datetime.datetime.now().strftime("%H:%M")
            st.session_state.messages.append(
                {"role": "user", "content": queued, "time": now_str, "sources": []}
            )
            chat_slot.markdown(_build_chat_feed_html(), unsafe_allow_html=True)
            try:
                with status_slot:
                    with st.spinner("Thinking..."):
                        _invoke_chain(queued)
            finally:
                status_slot.empty()
            chat_slot.markdown(_build_chat_feed_html(), unsafe_allow_html=True)
    else:
        chat_slot.markdown(_build_chat_feed_html(), unsafe_allow_html=True)

    # Auto-scroll chat feed to the newest message whenever messages update
    components.html(
        f"""
        <script>
        (function() {{
            const count = {len(st.session_state.messages)};
            const doc = window.parent.document;
            const scrollDown = () => {{
                const feed = doc.getElementById('rag-chat-feed') || doc.querySelector('.chat-feed');
                if (feed) {{
                    feed.scrollTop = feed.scrollHeight;
                }}
            }};
            scrollDown();
            setTimeout(scrollDown, 50);
            setTimeout(scrollDown, 200);
        }})();
        </script>
        """,
        height=0,
    )

    # Collapsible source citations for the latest assistant reply if available
    latest_sources = []
    for msg in reversed(st.session_state.messages):
        if msg["role"] == "assistant" and msg.get("sources"):
            latest_sources = msg["sources"]
            break

    if latest_sources:
        with st.expander(f"Sources ({len(latest_sources)})"):
            for idx, src in enumerate(latest_sources, start=1):
                page_txt = f" · Page {src['page']}" if src["page"] else ""
                st.markdown(
                    f'<div class="source-doc-card">'
                    f'<div class="source-doc-title">{idx}. {html.escape(src["source"])}{html.escape(page_txt)}</div>'
                    f'<div style="color:#475569;">{html.escape(src["excerpt"][:450])}{"..." if len(src["excerpt"]) > 450 else ""}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    # Interactive quick-starter chips when RAG is active & chat has only welcome message
    if is_active and len(st.session_state.messages) == 1:
        q1, q2, q3 = st.columns(3, gap="small")
        with q1:
            st.button(
                "Summarize",
                key="chip_sum",
                use_container_width=True,
                on_click=_queue_chat_prompt,
                args=("Provide a concise summary of the indexed documents.",),
            )
        with q2:
            st.button(
                "Key points",
                key="chip_key",
                use_container_width=True,
                on_click=_queue_chat_prompt,
                args=("What are the key takeaways and main points?",),
            )
        with q3:
            st.button(
                "Action items",
                key="chip_act",
                use_container_width=True,
                on_click=_queue_chat_prompt,
                args=("List the main steps, recommendations, or action items.",),
            )

    if st.session_state.chat_error:
        st.warning(st.session_state.chat_error)

    # In-pane bottom chat composer (keeps input strictly inside the right column)
    with st.form("chat_form", clear_on_submit=True):
        in_col, send_col = st.columns([5.5, 1.0], gap="small")
        with in_col:
            st.text_input(
                label="Message",
                placeholder="Ask a question about your documents...",
                label_visibility="collapsed",
                key="chat_input_box",
            )
        with send_col:
            st.form_submit_button(
                "➤",
                use_container_width=True,
                on_click=_queue_chat_prompt,
            )

    st.markdown(
        '<div class="chat-disclaimer">AI can make mistakes. Verify important information.</div>',
        unsafe_allow_html=True,
    )


def delete_vectorstore_dir(store_info):
    """Release Chroma SQLite/HNSW handles for a store and delete its directory."""
    if st.session_state.active_store_name == store_info["name"]:
        st.session_state.active_store_name = ""
        st.session_state.vector_store = None
        st.session_state.retriever = None
        st.session_state.chain = None
        st.session_state.memory = None
        st.session_state.active_files = []

    target_norm = os.path.normcase(os.path.normpath(store_info["path"]))
    for key, sys_obj in list(SharedSystemClient._identifer_to_system.items()):
        if os.path.normcase(os.path.normpath(key)) == target_norm:
            try:
                sys_obj.stop()
            except Exception:
                pass
            SharedSystemClient._identifer_to_system.pop(key, None)

    gc.collect()
    shutil.rmtree(store_info["path"])


def render_knowledge_stores_page():
    """Render the saved Chroma vectorstores manager page."""
    st.markdown('<div class="pane-title">Knowledge Bases</div>', unsafe_allow_html=True)
    st.caption("Select a saved knowledge base to load it into the assistant.")

    if st.session_state.error_message:
        st.error(st.session_state.error_message)
    elif st.session_state.success_message:
        st.success(st.session_state.success_message)

    stores = list_saved_stores()
    if not stores:
        st.info("No saved knowledge bases yet. Upload documents on Home to create one.")
        return

    for s in stores:
        c_info, c_load, c_del = st.columns([3.5, 1.0, 0.8], gap="small")
        emb_count = s["embeddings"]
        pill = (
            '<span class="status-pill pill-indexed">Indexed</span>'
            if emb_count > 0
            else '<span class="status-pill pill-empty">Empty</span>'
        )
        created_meta = s["meta"].get("created_at", "")
        files_meta = ", ".join(f["name"] for f in s["meta"].get("files", [])) or "Saved documents"

        with c_info:
            st.markdown(
                f'<div class="kb-card" style="margin-bottom:8px;">'
                f'<div style="display:flex;justify-content:space-between;align-items:center;">'
                f'<strong style="font-size:14px;color:#111827;">{html.escape(s["name"])}</strong>'
                f'{pill}'
                f'</div>'
                f'<div style="font-size:12px;color:#6B7280;margin-top:4px;">'
                f'{html.escape(files_meta)}{" · " + html.escape(created_meta) if created_meta else ""}'
                f'</div></div>',
                unsafe_allow_html=True,
            )
        with c_load:
            if st.button(
                "Load",
                key=f"load_store_{s['name']}",
                type="primary",
                disabled=(emb_count == 0),
                use_container_width=True,
            ):
                load_saved_vectorstore(s)
                if not st.session_state.error_message:
                    st.session_state.nav_page = "Home"
                st.rerun()
        with c_del:
            if st.button(
                "Delete",
                key=f"del_store_{s['name']}",
                type="secondary",
                use_container_width=True,
            ):
                try:
                    delete_vectorstore_dir(s)
                    st.session_state.error_message = ""
                    st.session_state.success_message = f"Deleted **{s['name']}**."
                except Exception as exc:
                    st.session_state.success_message = ""
                    st.session_state.error_message = f"Could not delete '{s['name']}': {exc}"
                st.rerun()


def render_settings_page():
    """Render the dedicated full-page Workspace Settings view."""
    st.markdown('<div class="pane-title">Settings</div>', unsafe_allow_html=True)
    st.caption("Configure your AI provider, API key, language, and retrieval preferences.")
    render_provider_settings(compact=False)


####################################################################
#                         Chatbot Main
####################################################################
def chatbot():
    render_sidebar()

    if st.session_state.nav_page == "Home":
        center_col, right_col = st.columns([1.05, 1.15], gap="large")
        with center_col:
            render_knowledge_pane()
        with right_col:
            render_assistant_pane()
    elif st.session_state.nav_page == "Knowledge Stores":
        render_knowledge_stores_page()
    else:
        render_settings_page()


if __name__ == "__main__":
    chatbot()
