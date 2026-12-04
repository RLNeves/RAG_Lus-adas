"""Streamlit page: a conversation about Os Lusíadas.

Run with:  uv run streamlit run app.py
The page only talks to lusiadas.chat. The conversation lives in the browser
session only (st.session_state); nothing is saved to disk.
"""

import streamlit as st

from lusiadas import chat

st.set_page_config(page_title="Os Lusíadas — conversa", page_icon="📜")
st.title("Conversa sobre *Os Lusíadas*")
st.caption(
    "As respostas usam apenas o texto do poema e indicam o canto e a estância de onde vêm. "
    "Pode fazer perguntas de seguimento."
)

if "session" not in st.session_state:
    st.session_state.session = chat.ChatSession()
session: chat.ChatSession = st.session_state.session

if st.sidebar.button("Nova conversa"):
    session.reset()
    st.rerun()

# The API key is only read from the environment (.env); the page never asks for it.
providers = list(chat.PROVIDERS)
provider = st.sidebar.radio(
    "Quem escreve as respostas",
    providers,
    index=providers.index(chat.default_provider()),
    format_func=lambda provider_id: chat.PROVIDERS[provider_id].label,
)


def show_answer(result: chat.Answer) -> None:
    if result.error:
        st.error(result.error)
        return
    st.markdown(result.text)
    st.caption(f"Respondido por: {result.model}")
    with st.expander(f"Estâncias usadas ({len(result.stanzas)})"):
        for stanza in result.stanzas:
            heading = f"**{stanza.reference}**"
            if stanza.title:
                heading += f" — *{stanza.title}*"
            st.markdown(heading)
            st.text("\n".join(stanza.verses))


for turn in session.turns:
    with st.chat_message("user"):
        st.markdown(turn.question)
    with st.chat_message("assistant"):
        show_answer(turn.answer)

if question := st.chat_input("Escreva a sua pergunta sobre o poema"):
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("A procurar no poema e a escrever a resposta…"):
            result = session.ask(question, provider=provider)
        show_answer(result)
