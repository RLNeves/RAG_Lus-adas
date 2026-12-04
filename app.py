"""Streamlit page: ask a question about Os Lusíadas.

Run with:  uv run streamlit run app.py
The page only talks to lusiadas.chat.
"""

import streamlit as st

from lusiadas import chat

st.set_page_config(page_title="Os Lusíadas — perguntas", page_icon="📜")
st.title("Perguntas sobre *Os Lusíadas*")
st.caption(
    "As respostas usam apenas o texto do poema e indicam o canto e a estância de onde vêm."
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


if question := st.chat_input("Escreva a sua pergunta sobre o poema"):
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("A procurar no poema e a escrever a resposta…"):
            result = chat.answer(question)
        show_answer(result)
