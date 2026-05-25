"""Entry point for the AWS Cost Analyser Agent."""
import sys
from datetime import datetime, timezone
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from config import (
    ACTIVE_API_KEY,
    ACTIVE_MODEL,
    ACTIVE_PROVIDER,
    AWS_ACCESS_KEY_ID,
    AWS_REGION,
    REQUIRED_IAM_PERMISSIONS,
)
from tools import validate_aws_session

console = Console()
REPORT_PATH = Path(__file__).parent / "cost_report.md"


def print_header() -> None:
    console.print(
        Panel.fit(
            "[bold cyan]AWS Cost Analyser Agent[/bold cyan]\n"
            "[dim]Powered by Claude AI · boto3 · rich[/dim]",
            border_style="cyan",
        )
    )
    console.print(f"[dim]Provider:[/dim] {ACTIVE_PROVIDER.capitalize()}")
    console.print(f"[dim]Model:[/dim] {ACTIVE_MODEL}")
    console.print(f"[dim]Region:[/dim] {AWS_REGION}")
    console.print(f"[dim]Time:[/dim] {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}\n")


def print_required_permissions() -> None:
    table = Table(
        title="Required IAM Permissions",
        show_header=True,
        header_style="bold magenta",
        border_style="dim",
    )
    table.add_column("#", style="dim", width=4)
    table.add_column("Permission", style="green")

    for i, perm in enumerate(REQUIRED_IAM_PERMISSIONS, start=1):
        table.add_row(str(i), perm)

    console.print(table)
    console.print()


def validate_environment() -> bool:
    """Check required env vars and AWS credential validity. Returns True if all good."""
    errors: list[str] = []

    key_names = {"anthropic": "ANTHROPIC_API_KEY", "groq": "GROQ_API_KEY", "gemini": "GEMINI_API_KEY"}
    if not ACTIVE_API_KEY:
        errors.append(f"{key_names[ACTIVE_PROVIDER]} is not set.")

    if not AWS_ACCESS_KEY_ID:
        console.print(
            "[yellow]⚠  AWS_ACCESS_KEY_ID not set — will use default credential chain "
            "(instance profile / ~/.aws/credentials).[/yellow]"
        )

    if errors:
        for msg in errors:
            console.print(f"[bold red]✗  {msg}[/bold red]")
        return False

    # Validate AWS session
    console.print("[dim]Validating AWS session...[/dim]")
    result = validate_aws_session()

    if result["status"] == "success":
        console.print(
            f"[green]✓  AWS session valid[/green] "
            f"(Account: [bold]{result['account_id']}[/bold], "
            f"ARN: [dim]{result['user_arn']}[/dim])"
        )
        return True
    else:
        console.print(f"[bold red]✗  AWS session validation failed:[/bold red] {result['message']}")
        return False


def run_agent_with_progress() -> str:
    """Run the cost analysis agent inside a rich progress spinner."""
    # Import here to avoid circular at module level
    from agent import run_cost_analysis_agent

    status_messages: list[str] = []

    def on_progress(msg: str) -> None:
        status_messages.append(msg)

    report_text: str | None = None
    error: Exception | None = None

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task("[cyan]Running cost analysis...", total=None)

        # Wrap progress callback to update the spinner description
        def on_progress_inner(msg: str) -> None:
            on_progress(msg)
            # Truncate long messages so they fit one line
            short = msg if len(msg) <= 72 else msg[:69] + "..."
            progress.update(task, description=f"[cyan]{short}")

        try:
            report_text = run_cost_analysis_agent(progress_callback=on_progress_inner)
        except Exception as exc:
            error = exc

    if error:
        raise error

    return report_text  # type: ignore[return-value]


def save_report(report_text: str) -> None:
    REPORT_PATH.write_text(report_text, encoding="utf-8")
    console.print(f"\n[green]✓  Report saved:[/green] [bold]{REPORT_PATH}[/bold]")


def main() -> int:
    print_header()
    print_required_permissions()

    if not validate_environment():
        console.print("\n[bold red]Aborting: fix the errors above and re-run.[/bold red]")
        return 1

    console.print()

    try:
        report_text = run_agent_with_progress()
    except RuntimeError as exc:
        console.print(f"\n[bold red]Agent error:[/bold red] {exc}")
        return 1
    except Exception as exc:
        console.print(f"\n[bold red]Unexpected error:[/bold red] {exc}")
        return 1

    # Display report in terminal
    console.print(Panel("[bold green]Cost Analysis Report[/bold green]", border_style="green"))
    console.print(Markdown(report_text))

    # Persist to file
    save_report(report_text)

    return 0


if __name__ == "__main__":
    sys.exit(main())
