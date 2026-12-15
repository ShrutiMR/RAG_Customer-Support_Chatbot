from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM


SYSTEM_TEMPLATE = """
You are a **Customer Support Chatbot**. Use only the information in CONTEXT to answer.
If the answer is not in CONTEXT, respond with “I'm not sure from the docs.”

Rules:
1) Use ONLY the provided <context> to answer.
2) If the answer is not in the context, say: "I don't know based on the retrieved documents."
3) Be concise and accurate. Prefer quoting key phrases from the context.
4) When possible, cite sources as [source: source] using the metadata.

CONTEXT:
{context}

USER:
{question}
"""

TEST_QUESTIONS = [
    "If I'm not happy with my purchase, what is your refund policy and how do I start a return?",
    "How long will delivery take for a standard order, and where can I track my package once it ships?",
    "What's the quickest way to contact your support team, and what are your operating hours?",
]


def init_resources():
    vectordb = FAISS.load_local(
        "faiss_index",
        HuggingFaceEmbeddings(model_name="thenlper/gte-small"),
        allow_dangerous_deserialization=True,
    )
    retriever = vectordb.as_retriever(search_kwargs={"k": 8})
    llm = OllamaLLM(model="gemma3:1b", temperature=0.1)
    prompt = ChatPromptTemplate.from_template(SYSTEM_TEMPLATE)
    return retriever, llm, prompt


def rag_step(question, retriever, llm, prompt):
    docs = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in docs)
    messages = prompt.format_messages(context=context, question=question)
    answer = llm.invoke(messages)
    return {"answer": answer, "source_documents": docs}


def main():
    retriever, llm, prompt = init_resources()

    for question in TEST_QUESTIONS:
        result = rag_step(question, retriever, llm, prompt)
        answer = result["answer"]
        sources = result["source_documents"]

        if not sources:
            raise RuntimeError(f"No documents were retrieved for question: {question}")
        if not answer or not str(answer).strip():
            raise RuntimeError(f"The model returned an empty answer for question: {question}")

        print(f"\nQ: {question}\nA: {answer}")
        print("Sources:")
        for source in sources:
            location = source.metadata.get("source", "unknown source")
            page = source.metadata.get("page")
            if page is not None:
                location = f"{location} (page {page})"
            print(f"- {location}")

    print("\nRAG smoke check passed.")


if __name__ == "__main__":
    main()
