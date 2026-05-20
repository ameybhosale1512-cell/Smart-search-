import streamlit as st
import auth
from database import SessionLocal, Logs, Documents
import admin
import json
import os
import rag_pipeline
import time
import markdown as md_lib

# ── PAGE CONFIG ────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Smart Search", page_icon="", layout="wide")

# ── SESSION STATE ──────────────────────────────────────────────────────────────
if "authenticated" not in st.session_state:
    st.session_state.update(
        {
            "authenticated": False,
            "chat_history": [],
            "vector_store_loaded": False,
            "user_id": None,
            "qa_pipeline": None,
            "username": "",
            "role": "",
            "processing_complete": False,
            "last_uploaded_ids": [],
        }
    )


# ── LOGGING ────────────────────────────────────────────────────────────────────
def log_action(user_id, action, details=""):
    db = SessionLocal()
    try:
        db.add(Logs(user_id=user_id, action=action, details=json.dumps(details)))
        db.commit()
    except Exception as e:
        print(f"Logging Error: {e}")
        db.rollback()
    finally:
        db.close()


# ── CSS INJECTION — reads from styles.css ─────────────────────────────────────
def inject_css():
    css_path = os.path.join(os.path.dirname(__file__), "styles.css")
    with open(css_path, "r", encoding="utf-8") as f:
        css = f.read()
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


# ── RENDER BUBBLE ──────────────────────────────────────────────────────────────
def render_bubble(role, content, username, ghost=False):
    g = " ghost" if ghost else ""
    if role == "user":
        st.markdown(
            f"""
<div class="msg-row">
  <span class="msg-name user{g}">{username}</span>
  <div class="bubble user{g}">{content}</div>
</div>""",
            unsafe_allow_html=True,
        )
    else:
        rendered = md_lib.markdown(content, extensions=["nl2br", "fenced_code"])
        st.markdown(
            f"""
<div class="msg-row">
  <span class="msg-name bot{g}">Smarty</span>
  <div class="bubble bot{g}">{rendered}</div>
</div>""",
            unsafe_allow_html=True,
        )


# ══════════════════════════════════════════════════════════════════════════════
#  LOGIN PAGE
# ══════════════════════════════════════════════════════════════════════════════
def show_login_page():
    inject_css()

    st.markdown(
        """
<style>
/* Constrain login page width */
.main .block-container { max-width: 460px; }
</style>
<div class="login-card">
  <div class="login-logo"><span>Smart Search</span></div>
  <p class="login-sub">Your AI-powered document assistant</p>
</div>
""",
        unsafe_allow_html=True,
    )

    tab1, tab2 = st.tabs(["Sign In", "Create Account"])

    with tab1:
        with st.form("login_form"):
            username = st.text_input("Username", placeholder="Enter your username")
            password = st.text_input(
                "Password", type="password", placeholder="••••••••"
            )
            if st.form_submit_button("Sign In", use_container_width=True):
                user = auth.authenticate_user(username, password)
                if user:
                    st.session_state.update(
                        {
                            "authenticated": True,
                            "user_id": user.id,
                            "username": user.username,
                            "role": user.role,
                        }
                    )
                    log_action(user.id, "LOGIN", "User logged in")
                    st.rerun()
                else:
                    st.error("Invalid username or password.")

    with tab2:
        with st.form("reg_form"):
            new_user = st.text_input("Username", placeholder="Choose a username")
            new_email = st.text_input("Email", placeholder="you@example.com")
            new_pass = st.text_input(
                "Password", type="password", placeholder="••••••••"
            )
            new_role = st.selectbox("Role", ["user", "admin"])
            if st.form_submit_button("Create Account", use_container_width=True):
                if auth.create_user(new_user, new_email, new_pass, role=new_role):
                    st.success(f"Account created as '{new_role}'. Please sign in.")
                else:
                    st.error("That username already exists.")


# ══════════════════════════════════════════════════════════════════════════════
#  USER CHAT INTERFACE
# ══════════════════════════════════════════════════════════════════════════════
def show_user_app():
    inject_css()
    user_id = st.session_state.user_id
    username = st.session_state.username

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("Upload Documents")
        files = st.file_uploader("Upload PDF", type=["pdf"], accept_multiple_files=True)

        current_file_ids = [f.name + str(f.size) for f in files] if files else []
        if st.session_state.last_uploaded_ids != current_file_ids:
            st.session_state.processing_complete = False
            st.session_state.last_uploaded_ids = current_file_ids

        if files:
            if not st.session_state.processing_complete:
                if st.button("Process Documents", use_container_width=True):
                    progress_bar = st.progress(0, text="Starting engine...")
                    st.session_state.qa_pipeline = None
                    st.session_state.chat_history = []
                    st.session_state.vector_store_loaded = False

                    user_path = f"data/user_{user_id}"
                    os.makedirs(user_path, exist_ok=True)
                    all_chunks = []
                    total_files = len(files)

                    for i, f in enumerate(files):
                        progress = int((i / total_files) * 80)
                        progress_bar.progress(progress, text=f"Scanning {f.name}...")
                        path = os.path.join(user_path, f.name)
                        with open(path, "wb") as b:
                            b.write(f.getbuffer())
                        docs = rag_pipeline.load_documents_with_ocr(path)
                        file_chunks = rag_pipeline.get_text_chunks(docs)
                        all_chunks.extend(file_chunks)

                        db = SessionLocal()
                        existing = (
                            db.query(Documents)
                            .filter_by(filename=f.name, user_id=user_id)
                            .first()
                        )
                        if existing:
                            existing.chunk_count = len(file_chunks)
                        else:
                            db.add(
                                Documents(
                                    filename=f.name,
                                    file_path=path,
                                    user_id=user_id,
                                    chunk_count=len(file_chunks),
                                )
                            )
                        db.commit()
                        db.close()

                    if all_chunks:
                        progress_bar.progress(90, text="Building Index...")
                        rag_pipeline.create_vector_store(all_chunks, user_id)
                        progress_bar.progress(100, text="Done!")
                        time.sleep(0.5)
                        st.session_state.processing_complete = True
                        st.rerun()
                    else:
                        st.warning(
                            "No text could be extracted from the uploaded files."
                        )
            else:
                st.success("System Ready")
        else:
            st.info("Upload a PDF to get started.")

    # ── Main area ─────────────────────────────────────────────────────────────
    st.title("Smart Search")

    if (
        st.session_state.processing_complete
        and not st.session_state.vector_store_loaded
    ):
        try:
            st.session_state.qa_pipeline = rag_pipeline.build_rag_pipeline(user_id)
            st.session_state.vector_store_loaded = True
        except Exception as e:
            st.warning(f"Could not load the RAG pipeline: {e}")

    # Ready banner
    if st.session_state.processing_complete and not st.session_state.chat_history:
        st.markdown(
            """
<div class="ready-banner">
  <span class="ready-title">Documents indexed!</span>
  <span class="ready-hint">Ask Smarty anything — it knows your documents.</span>
  <span class="ready-arrow">&#8595;</span>
</div>""",
            unsafe_allow_html=True,
        )

    # Chat history
    history = st.session_state.chat_history
    waiting = bool(history and history[-1]["role"] == "user")

    st.markdown('<div class="chat-wrapper">', unsafe_allow_html=True)
    for idx, msg in enumerate(history):
        is_ghost = waiting and (idx < len(history) - 1)
        render_bubble(msg["role"], msg["content"], username, ghost=is_ghost)
    st.markdown("</div>", unsafe_allow_html=True)

    thinking_ph = st.empty()

    if prompt := st.chat_input("Ask a question about your documents..."):
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        st.rerun()

    if history and history[-1]["role"] == "user":
        with thinking_ph:
            st.markdown(
                """
<div class="thinking-row">
  <span class="msg-name bot" style="margin:0">Smarty</span>
  <div class="thinking-dots"><span></span><span></span><span></span></div>
</div>""",
                unsafe_allow_html=True,
            )

        if st.session_state.qa_pipeline:
            try:
                answer = st.session_state.qa_pipeline(history[-1]["content"])
                thinking_ph.empty()
                st.session_state.chat_history.append(
                    {"role": "assistant", "content": answer}
                )
                log_action(user_id, "QUERY", {"q": history[-1]["content"], "a": answer})
                st.rerun()
            except Exception as e:
                thinking_ph.empty()
                st.error(f"Error: {e}")
        else:
            thinking_ph.empty()
            st.session_state.chat_history.append(
                {
                    "role": "assistant",
                    "content": "Please upload and process documents first.",
                }
            )
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
#  ROUTING
# ══════════════════════════════════════════════════════════════════════════════
if not st.session_state.authenticated:
    show_login_page()
else:
    st.sidebar.markdown("---")
    st.sidebar.caption(f"Logged in as  **{st.session_state.username}**")

    if st.sidebar.button("Logout", use_container_width=True):
        st.session_state.clear()
        st.rerun()

    if st.session_state.role == "admin":
        inject_css()
        admin.show_admin_dashboard()
    else:
        show_user_app()
