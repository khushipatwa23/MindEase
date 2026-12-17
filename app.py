"""MindEase Streamlit app.

    streamlit run app.py                          # retrieval mode, works on any laptop (CPU)
    streamlit run app.py -- --llm falcon          # + Falcon-7B LoRA fallback (NVIDIA GPU)
    streamlit run app.py -- --embedder tfidf      # offline matcher, no model download
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys

import streamlit as st

from mindease.responder import MOTIVATIONAL_TIPS
from mindease.ui_content import BREATHE_HTML, CSS, HELP_MD, SUGGESTIONS, THEME_LABELS


def _apply_cli_args() -> None:
    """Options after `--` override environment variables (Streamlit passes them through)."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--llm", choices=["off", "falcon"])
    parser.add_argument("--embedder", choices=["auto", "minilm", "tfidf"])
    parser.add_argument("--debug", action="store_true")
    args, _ = parser.parse_known_args(sys.argv[1:])
    if args.llm:
        os.environ["MINDEASE_LLM"] = args.llm
    if args.embedder:
        os.environ["MINDEASE_EMBEDDER"] = args.embedder
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    for noisy in ("httpx", "httpx2", "urllib3", "sentence_transformers", "huggingface_hub", "filelock", "transformers"):
        logging.getLogger(noisy).setLevel(logging.ERROR)


@st.cache_resource(show_spinner="Waking MindEase up… (the first run downloads a small model)")
def load_bot():
    from mindease.responder import MindEase

    return MindEase()


def theme_card(theme: str | None) -> str:
    if theme in THEME_LABELS:
        icon, label = THEME_LABELS[theme]
        body = f"<span style='font-size:1.4rem'>{icon}</span> {label}"
    else:
        body = "<span style='opacity:.7'>Share how you feel and I'll reflect it back.</span>"
    return f"<div class='side-card'><b>What I'm hearing</b><br>{body}</div>"


def main() -> None:
    st.set_page_config(page_title="MindEase · mood support", page_icon="🧠", layout="wide")
    _apply_cli_args()
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)

    bot = load_bot()
    ss = st.session_state
    ss.setdefault("messages", [])
    ss.setdefault("theme", None)
    ss.setdefault("tip", random.choice(MOTIVATIONAL_TIPS))

    def handle(text: str) -> None:
        reply = bot.respond(text)
        ss.messages.append({"role": "user", "content": text})
        ss.messages.append({"role": "assistant", "content": reply.text})
        if reply.theme:
            ss.theme = reply.theme

    # ---------------- Sidebar ----------------
    with st.sidebar:
        st.markdown(theme_card(ss.theme), unsafe_allow_html=True)
        st.markdown(
            f"<div class='side-card'><b>💡 Today's reminder</b><br>{ss.tip}</div>",
            unsafe_allow_html=True,
        )
        st.markdown("**Try saying…**")
        for s in SUGGESTIONS:
            if st.button(s, use_container_width=True, key=f"sugg-{s}"):
                handle(s.split(" ", 1)[1])
                st.rerun()  # redraw the sidebar with the new theme
        st.divider()
        if st.button("🧹 New conversation", use_container_width=True):
            ss.messages, ss.theme = [], None
            st.rerun()
        st.caption(bot.mode)

    # ---------------- Main ----------------
    st.markdown(
        "<div id='hero'><h1>🧠 MindEase</h1><p>A gentle space to talk about how you feel 💜</p></div>",
        unsafe_allow_html=True,
    )
    chat_tab, breathe_tab, help_tab = st.tabs(["💬 Chat", "🌬️ Breathe", "📞 Get help"])

    with chat_tab:
        history = st.container(height=520, border=True)
        prompt = st.chat_input("Tell me how you're feeling...")
        if prompt and prompt.strip():
            handle(prompt.strip())
            st.rerun()  # refresh the sidebar theme card too
        with history:
            if not ss.messages:
                st.markdown(
                    "<div class='empty'><h3>Hi, I'm MindEase 🌸</h3>How are you feeling today?</div>",
                    unsafe_allow_html=True,
                )
            for m in ss.messages:
                with st.chat_message(m["role"], avatar="🙂" if m["role"] == "user" else "💜"):
                    st.markdown(m["content"])

    with breathe_tab:
        st.markdown(BREATHE_HTML, unsafe_allow_html=True)

    with help_tab:
        st.markdown(HELP_MD)


if __name__ == "__main__":
    main()
