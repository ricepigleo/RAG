"""Start the RAG web application."""
if __name__ == "__main__":
    from ollama_runtime import ensure_ollama_running
    from model_client import ensure_model_service

    ensure_ollama_running()
    ensure_model_service()

    import ui

    demo = ui.create_interface()
    demo.launch(debug=True, share=True)
