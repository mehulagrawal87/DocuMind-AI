# RAG Chatbot Powered by LangChain, OpenAI, Google Generative AI and Hugging Face 🤗

< **[🚀 Live Demo – Try DocuMind AI](https://documind-ai99.streamlit.app/)**

<div align="center">
  <img src="https://github.com/AlaGrine/RAG_chatabot_with_Langchain/blob/main/data/docs/RAG_architecture.png" alt="RAG Architecture">
  <p>RAG architecture with LangChain components.</p>
</div>

## Project Overview

Although Large Language Models (LLMs) are powerful and capable of generating creative content, they can produce outdated or incorrect information because they are trained on static data. To overcome this limitation, Retrieval-Augmented Generation (RAG) systems connect LLMs to external data sources to provide more relevant and reliable answers.

The aim of this project is to build a RAG chatbot using LangChain, powered by **OpenAI, Google Generative AI, and Hugging Face APIs**.

You can upload documents in TXT, PDF, CSV, or DOCX formats and chat with your data. Relevant document chunks are retrieved and sent to the LLM along with your questions to generate context-aware responses.

Throughout this project, we explore the different components of a RAG system, from document loaders to conversational retrieval chains. Additionally, we developed an interactive user interface using Streamlit.

## Live Demo

Experience the deployed application here:

**[https://documind-ai99.streamlit.app/](https://documind-ai99.streamlit.app/)**

## Installation

This project requires Python 3 and the following Python libraries:

- `langchain`
- `langchain-openai`
- `langchain-google-genai`
- `chromadb`
- `streamlit`

The complete list of dependencies can be found in `requirements.txt`.

## Instructions

To run the application locally:

1. Create a virtual environment:

   ```bash
   python -m venv langchain_env
   ```

2. Activate the virtual environment on Windows:

   ```bash
   .\langchain_env\Scripts\activate
   ```

3. Navigate to the project directory:

   ```bash
   cd RAG_Chatabot_Langchain
   ```

4. Install the required dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Start the Streamlit application:

   ```bash
   streamlit run RAG_app.py
   ```

6. In the sidebar, select the LLM provider (OpenAI, Google Generative AI, or Hugging Face), choose an LLM (GPT-3.5, GPT-4, Gemini Pro, or Mistral-7B-Instruct-v0.2), adjust its parameters, and enter your API keys.

7. Create or load a Chroma vector store.

8. Upload your documents and start chatting with your data to receive AI-generated answers.

## Blog Post

I wrote a blog post explaining this project. You can find it here:

[ RAG Chatbot Powered by LangChain, OpenAI, Google Generative AI and Hugging Face APIs](https://medium.com/@alaeddine.grine/rag-chatbot-powered-by-langchain-openai-google-generative-ai-and-hugging-face-apis-6a9b9d7d59db)

---

**Built with ❤️ using Python, LangChain, Streamlit, and ChromaDB.**
