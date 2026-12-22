"""Interactive CLI chat mode for selecting PDFs and asking grounded questions."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.api.main import AppServices, build_default_services
from src.config import Settings, configure_logging, get_settings
from src.generation.rag_chain import LLMServiceError
from src.generation.schemas import QueryResponse

logger = logging.getLogger(__name__)

ALL_DOCS_LABEL = "All indexed documents"


def discover_available_pdfs(
    data_dir: Path,
    indexed_docs: list[str],
) -> list[tuple[str, Path | None, bool]]:
    """Return sorted tuples of (doc_name, disk_path_or_none, is_indexed)."""
    indexed_set = set(indexed_docs)
    disk_pdfs: dict[str, Path] = {}

    if data_dir.exists() and data_dir.is_dir():
        for path in sorted(data_dir.iterdir(), key=lambda p: p.name.lower()):
            if path.is_file() and path.suffix.lower() == ".pdf":
                disk_pdfs[path.name] = path

    all_names = sorted(set(disk_pdfs.keys()) | indexed_set, key=str.lower)
    return [(name, disk_pdfs.get(name), name in indexed_set) for name in all_names]


def render_answer(console: Console, response: QueryResponse) -> None:
    """Render a structured QueryResponse with citations and latency metrics."""
    if response.found_in_context:
        conf = response.confidence.value.upper()
        title = f"[bold green]Answer[/bold green] · Confidence: [bold]{conf}[/bold]"
        border_style = "green"
    else:
        title = "[bold yellow]Not Found in Context[/bold yellow] · Explicit Refusal"
        border_style = "yellow"

    console.print(Panel(response.answer, title=title, border_style=border_style, expand=False))

    if response.citations:
        citation_lines: list[str] = []
        for idx, citation in enumerate(response.citations, start=1):
            citation_lines.append(
                f"[bold cyan][{idx}] {citation.document}[/bold cyan] (page {citation.page})\n"
                f"    [italic]\"{citation.quote}\"[/italic]"
            )
        console.print(
            Panel(
                "\n\n".join(citation_lines),
                title="[bold cyan]Citations[/bold cyan]",
                border_style="cyan",
                expand=False,
            )
        )

    lat = response.latency
    cache_tag = " | [bold green]CACHE HIT ($0)[/bold green]" if response.cache_hit else ""
    console.print(
        f"[dim]Latency: retrieval={lat.retrieval_ms:.1f}ms | rerank={lat.rerank_ms:.1f}ms | "
        f"generation={lat.generation_ms:.1f}ms | total={lat.total_ms:.1f}ms | "
        f"chunks={response.retrieved_chunks_count}[/dim]{cache_tag}\n"
    )


def _ensure_embedder_loaded(console: Console, services: AppServices) -> None:
    """Load the embedding model outside Rich's spinner so HF progress bars render cleanly."""
    embedder = services.ingestion_pipeline.embedder
    if hasattr(embedder, "is_loaded") and not embedder.is_loaded:
        model = services.settings.embedding_model
        console.print(
            f"[bold blue]Loading local embedding model ({model})...[/bold blue]\n"
            "[dim]Uses local cache when available (first run downloads ~470MB).[/dim]"
        )
        embedder.warmup()
        console.print("[green]Embedding model ready.[/green]\n")


def _ensure_query_models_loaded(console: Console, services: AppServices) -> None:
    """Load embedding and reranker models outside Rich's spinner before querying."""
    _ensure_embedder_loaded(console, services)
    reranker = services.rag_chain.reranker
    if hasattr(reranker, "is_loaded") and not reranker.is_loaded:
        model = services.settings.reranker_model
        console.print(
            f"[bold blue]Loading local reranker model ({model})...[/bold blue]\n"
            "[dim]Uses local cache when available (first run downloads ~470MB).[/dim]"
        )
        reranker.warmup()
        console.print("[green]Reranker model ready.[/green]\n")


def _ingest_single_pdf(
    console: Console,
    services: AppServices,
    pdf_path: Path,
    doc_name: str | None = None,
) -> str | None:
    resolved_name = doc_name or pdf_path.name
    _ensure_embedder_loaded(console, services)
    try:
        with console.status(f"[bold blue]Indexing {resolved_name}...[/bold blue]"):
            report = services.ingestion_pipeline.ingest_pdf(pdf_path, doc_name=resolved_name)
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[bold red]Ingestion error:[/bold red] {exc}")
        return None

    if report.total_chunks == 0:
        console.print(
            f"[yellow]No extractable text found in {resolved_name} "
            "(it may be a scanned image PDF).[/yellow]"
        )
        return None

    console.print(
        f"[green]Indexed {resolved_name}[/green] — "
        f"{report.total_pages} page(s), {report.total_chunks} chunk(s) "
        f"in {report.total_ms:.0f}ms.\n"
    )
    return resolved_name


def select_document_interactive(
    console: Console,
    services: AppServices,
    input_fn: Callable[[str], str] = input,
) -> tuple[str | None, bool]:
    """Prompt the user to select a PDF (or all indexed docs) to chat with.

    Returns:
        (selected_doc_name_or_none_for_all, should_continue)
    """
    while True:
        available = discover_available_pdfs(
            services.settings.data_dir,
            services.bm25_index.documents,
        )

        table = Table(title="Available Documents", show_lines=False)
        table.add_column("#", style="bold cyan", justify="right")
        table.add_column("Document", style="bold")
        table.add_column("Status")

        has_indexed = bool(services.bm25_index.documents)
        if has_indexed:
            table.add_row(
                "0",
                ALL_DOCS_LABEL,
                f"[green]{len(services.bm25_index.documents)} indexed[/green]",
            )

        for idx, (name, _path, is_indexed) in enumerate(available, start=1):
            status_label = (
                "[green]indexed[/green]" if is_indexed else "[yellow]not indexed yet[/yellow]"
            )
            table.add_row(str(idx), name, status_label)

        if available or has_indexed:
            console.print(table)
        else:
            console.print(
                Panel(
                    f"No PDFs found in [bold]{services.settings.data_dir}[/bold] "
                    "and no documents are indexed yet.\n"
                    "Type [bold]P[/bold] to provide a PDF file path, or drop PDFs into "
                    f"[bold]{services.settings.data_dir}[/bold] and press [bold]R[/bold].",
                    title="No Documents Available",
                    border_style="yellow",
                )
            )

        console.print(
            "[dim]Enter a number to select | [bold]P[/bold] add PDF path | "
            "[bold]R[/bold] ingest all PDFs in data/pdfs | [bold]Q[/bold] quit[/dim]"
        )

        try:
            choice = input_fn("Select document > ").strip()
        except (EOFError, KeyboardInterrupt):
            return None, False

        lowered = choice.lower()
        if lowered in {"q", "quit", "exit", "/exit", "/quit"}:
            return None, False

        if lowered == "p":
            try:
                raw_path = input_fn("PDF file path > ").strip().strip('"').strip("'")
            except (EOFError, KeyboardInterrupt):
                return None, False
            if not raw_path:
                continue
            ingested = _ingest_single_pdf(console, services, Path(raw_path))
            if ingested:
                return ingested, True
            continue

        if lowered == "r":
            if not services.settings.data_dir.exists():
                console.print(
                    f"[yellow]Directory does not exist: {services.settings.data_dir}[/yellow]\n"
                )
                continue
            _ensure_embedder_loaded(console, services)
            with console.status(
                f"[bold blue]Indexing all PDFs in {services.settings.data_dir}...[/bold blue]"
            ):
                report = services.ingestion_pipeline.ingest_directory(services.settings.data_dir)
            if report.total_chunks == 0:
                console.print("[yellow]No PDFs with extractable text found.[/yellow]\n")
            else:
                console.print(
                    f"[green]Indexed {len(report.documents_processed)} document(s)[/green] — "
                    f"{report.total_pages} page(s), {report.total_chunks} chunk(s) "
                    f"in {report.total_ms:.0f}ms.\n"
                )
            continue

        if choice.isdigit():
            selected_idx = int(choice)
            if selected_idx == 0 and has_indexed:
                return None, True
            if 1 <= selected_idx <= len(available):
                doc_name, disk_path, is_indexed = available[selected_idx - 1]
                if not is_indexed:
                    if disk_path is None:
                        console.print(f"[red]File not found on disk for {doc_name}.[/red]\n")
                        continue
                    ingested = _ingest_single_pdf(console, services, disk_path, doc_name=doc_name)
                    if not ingested:
                        continue
                return doc_name, True

        console.print("[red]Invalid option. Please choose a listed number, P, R, or Q.[/red]\n")


def _print_help(console: Console) -> None:
    console.print(
        Panel(
            "[bold]/switch[/bold] — Choose a different PDF (or all indexed documents)\n"
            "[bold]/ingest[/bold] — Index a new PDF path or re-index data/pdfs/\n"
            "[bold]/docs[/bold]   — List currently indexed documents\n"
            "[bold]/help[/bold]   — Show available commands\n"
            "[bold]/exit[/bold]   — Quit chat mode",
            title="Chat Commands",
            border_style="blue",
            expand=False,
        )
    )


def run_chat_session(
    services: AppServices,
    console: Console | None = None,
    input_fn: Callable[[str], str] = input,
    initial_doc: str | None = None,
) -> int:
    """Run the interactive document selection and Q&A chat loop."""
    active_console = console or Console()
    active_console.print(
        Panel(
            "[bold]Regulation RAG Assistant — Interactive Chat Mode[/bold]\n"
            "Hybrid Search (Qdrant + BM25 + RRF) · Cross-Encoder Reranking · "
            "Strict Verifiable Citations",
            border_style="blue",
        )
    )

    if initial_doc:
        active_doc: str | None = initial_doc
        if initial_doc not in services.bm25_index.documents:
            candidate_path = Path(initial_doc)
            if not candidate_path.exists():
                candidate_path = services.settings.data_dir / initial_doc
            if candidate_path.exists():
                ingested = _ingest_single_pdf(active_console, services, candidate_path)
                if not ingested:
                    return 1
                active_doc = ingested
            else:
                active_console.print(
                    f"[bold red]Document not found:[/bold red] {initial_doc}\n"
                )
                return 1
    else:
        active_doc, should_continue = select_document_interactive(
            active_console,
            services,
            input_fn=input_fn,
        )
        if not should_continue:
            active_console.print("[dim]Goodbye.[/dim]")
            return 0

    def _print_scope_banner() -> None:
        scope = active_doc if active_doc else ALL_DOCS_LABEL
        active_console.print(
            f"\n[bold green]Chat ready[/bold green] · Scope: [bold cyan]{scope}[/bold cyan]\n"
            "[dim]Ask directly, or use /switch, /ingest, /docs, /help, /exit.[/dim]\n"
        )

    _print_scope_banner()

    while True:
        try:
            user_input = input_fn("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            active_console.print("\n[dim]Goodbye.[/dim]")
            return 0

        if not user_input:
            continue

        cmd = user_input.lower()
        if cmd in {"/exit", "/quit", "exit", "quit"}:
            active_console.print("[dim]Goodbye.[/dim]")
            return 0

        if cmd == "/help":
            _print_help(active_console)
            continue

        if cmd == "/docs":
            docs = services.bm25_index.documents
            if docs:
                active_console.print(
                    "[bold]Indexed documents:[/bold] " + ", ".join(docs) + "\n"
                )
            else:
                active_console.print("[yellow]No documents indexed yet.[/yellow]\n")
            continue

        if cmd == "/switch":
            new_doc, should_continue = select_document_interactive(
                active_console,
                services,
                input_fn=input_fn,
            )
            if not should_continue:
                active_console.print("[dim]Goodbye.[/dim]")
                return 0
            active_doc = new_doc
            _print_scope_banner()
            continue

        if cmd == "/ingest":
            try:
                raw_path = input_fn(
                    f"PDF path (leave blank to ingest all in {services.settings.data_dir}) > "
                ).strip().strip('"').strip("'")
            except (EOFError, KeyboardInterrupt):
                active_console.print("\n[dim]Goodbye.[/dim]")
                return 0

            if raw_path:
                ingested = _ingest_single_pdf(active_console, services, Path(raw_path))
                if ingested:
                    active_doc = ingested
                    _print_scope_banner()
            else:
                _ensure_embedder_loaded(active_console, services)
                with active_console.status(
                    f"[bold blue]Indexing all PDFs in {services.settings.data_dir}...[/bold blue]"
                ):
                    report = services.ingestion_pipeline.ingest_directory(
                        services.settings.data_dir
                    )
                active_console.print(
                    f"[green]Indexed {len(report.documents_processed)} document(s)[/green] — "
                    f"{report.total_chunks} chunk(s) in {report.total_ms:.0f}ms.\n"
                )
            continue

        if len(user_input) < 3:
            active_console.print(
                "[yellow]Please enter a question with at least 3 characters.[/yellow]\n"
            )
            continue

        try:
            _ensure_query_models_loaded(active_console, services)
            with active_console.status(
                "[bold blue]Searching & generating grounded answer...[/bold blue]"
            ):
                response = services.rag_chain.answer(
                    question=user_input,
                    doc_name=active_doc,
                )
        except LLMServiceError as exc:
            active_console.print(
                Panel(
                    f"{exc}\n\n"
                    "[dim]Tip: This is usually a temporary Gemini server spike (503/429). "
                    "Retry your question in a few seconds or adjust GEMINI_MODEL / "
                    "GEMINI_FALLBACK_MODEL in .env.[/dim]",
                    title="[bold yellow]LLM Temporarily Unavailable[/bold yellow]",
                    border_style="yellow",
                    expand=False,
                )
            )
            continue
        except RuntimeError as exc:
            active_console.print(f"[bold red]Configuration error:[/bold red] {exc}\n")
            continue
        except Exception as exc:  # pragma: no cover - defensive runtime safeguard
            logger.exception("Unexpected error during chat query")
            active_console.print(f"[bold red]Unexpected error:[/bold red] {exc}\n")
            continue

        render_answer(active_console, response)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="Regulation RAG Assistant CLI — launch interactive PDF Q&A chat mode.",
    )
    subparsers = parser.add_subparsers(dest="command")

    start_parser = subparsers.add_parser(
        "start",
        help="Start interactive chat mode (select a PDF and ask questions directly).",
    )
    start_parser.add_argument(
        "--doc",
        dest="doc_name",
        default=None,
        help="Optional PDF filename or path to open directly in chat mode.",
    )
    start_parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show detailed stage-by-stage retrieval and generation logs in the terminal.",
    )

    parser.add_argument(
        "--doc",
        dest="doc_name",
        default=None,
        help="Optional PDF filename or path to open directly in chat mode.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show detailed stage-by-stage retrieval and generation logs in the terminal.",
    )
    return parser


def main(argv: list[str] | None = None, settings: Settings | None = None) -> int:
    """CLI entry point supporting `python -m src.cli start` and `python -m src.cli`."""
    parser = build_parser()
    args = parser.parse_args(argv)

    resolved_settings = settings or get_settings()
    configure_logging("INFO" if args.verbose else "WARNING")

    console = Console()
    try:
        services = build_default_services(resolved_settings)
    except RuntimeError as exc:
        console.print(
            f"[bold red]Failed to initialize local storage:[/bold red] {exc}\n"
            "[dim]Tip: Stop any running uvicorn server using the same local Qdrant folder "
            "before starting standalone CLI mode.[/dim]"
        )
        return 1

    try:
        return run_chat_session(
            services=services,
            console=console,
            initial_doc=args.doc_name,
        )
    finally:
        services.close()


if __name__ == "__main__":
    sys.exit(main())
