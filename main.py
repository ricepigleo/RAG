"""Start the local RAG web application."""


if __name__ == "__main__":
    from ollama_runtime import ensure_ollama_running

    # Start Ollama before importing the UI and loading the embedding models.
    ensure_ollama_running()

    import ui

    demo = ui.create_interface()
    demo.launch(debug=True, share=True)
