from rag_assistant.ingestion import ingest_handbook


if __name__ == "__main__":
    count = ingest_handbook()
    print(f"Indexed {count} handbook chunks.")
