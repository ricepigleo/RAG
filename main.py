"""Start the local RAG web application."""
import ui


if __name__ == "__main__":
    demo = ui.create_interface()
    demo.launch(debug=True, share=True)
