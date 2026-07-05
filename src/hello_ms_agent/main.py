import asyncio
import os
import sys

from agent_framework import Agent
from agent_framework.openai import OpenAIChatCompletionClient
from dotenv import load_dotenv

from hello_ms_agent.financial_reconcile import format_reconciliation
from hello_ms_agent.rag import DocumentStore, create_tools

load_dotenv()

EXIT_COMMANDS = {"exit", "quit", "bye", "/exit", "/quit"}


def create_agent(store: DocumentStore) -> Agent:
    return Agent(
        client=OpenAIChatCompletionClient(
            api_key=os.environ["FIREWORKS_API_KEY"],
            base_url=os.environ.get(
                "FIREWORKS_BASE_URL", "https://api.fireworks.ai/inference/v1"
            ),
            model=os.environ.get(
                "FIREWORKS_MODEL", "accounts/fireworks/models/deepseek-v3p1"
            ),
        ),
        name="DocumentChatAgent",
        instructions=(
            "You are a financial document assistant with structured access to indexed statements. "
            "Use the right tool for each question:\n"
            "- get_statement_summary for balances, due dates, limits, and rewards\n"
            "- list_transactions for full or paginated transaction history\n"
            "- query_transactions for exact merchant, date, or amount lookups\n"
            "- search_documents for narrative terms, fees, and non-tabular statement text\n"
            "Always cite sources using the citation format returned by tools "
            "(filename, page, section). "
            "Never invent transactions, balances, or dates that were not returned by a tool. "
            "If the user asks for all transactions, use list_transactions and paginate until complete. "
            "If information is missing, say so explicitly."
        ),
        tools=create_tools(store),
    )


async def stream_response(agent: Agent, message: str, session) -> None:
    print("Assistant: ", end="", flush=True)
    stream = agent.run(message, session=session, stream=True)
    async for update in stream:
        if update.text:
            print(update.text, end="", flush=True)
    print()


def ingest_documents(store: DocumentStore, force: bool = False) -> None:
    print("Indexing documents...")
    stats = store.ingest(force=force)
    print(
        f"Indexed {stats['files_processed']} file(s), "
        f"skipped {stats['files_skipped']} unchanged file(s), "
        f"added {stats['chunks_added']} chunk(s) and "
        f"{stats['transactions_added']} transaction row(s)."
    )
    print(
        f"Store totals: {store.chunk_count} chunk(s), "
        f"{store.transaction_count} transaction row(s)."
    )

    for report in store.reconciliation_reports:
        print(format_reconciliation(report))
        print()


async def chat_loop(store: DocumentStore) -> None:
    agent = create_agent(store)
    session = agent.create_session()
    model = os.environ.get(
        "FIREWORKS_MODEL", "accounts/fireworks/models/deepseek-v3p1"
    )

    print("Document chat agent ready. Ask questions about your indexed files.")
    print(f"Model: {model}")
    print(f"Documents folder: {store.documents_dir.resolve()}")
    print(f"Indexed chunks: {store.chunk_count}")
    print(f"Indexed transactions: {store.transaction_count}")
    print("Commands: exit, quit, bye (or Ctrl+C)\n")

    while True:
        try:
            user_input = await asyncio.to_thread(input, "You: ")
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        message = user_input.strip()
        if not message:
            continue
        if message.lower() in EXIT_COMMANDS:
            print("Goodbye!")
            break

        try:
            await stream_response(agent, message, session)
        except Exception as exc:
            print(f"\nError: {exc}\n", file=sys.stderr)
        print()


def main() -> None:
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")

    force_reindex = "--reindex" in sys.argv
    ingest_only = "--ingest-only" in sys.argv

    store = DocumentStore()
    ingest_documents(store, force=force_reindex)

    if ingest_only:
        return

    asyncio.run(chat_loop(store))


if __name__ == "__main__":
    main()
