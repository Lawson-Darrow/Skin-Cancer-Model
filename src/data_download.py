import argparse
import shutil
import subprocess
from pathlib import Path


def _run_command(command: list[str], cwd: Path | None = None) -> None:
    result = subprocess.run(
        command,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed: {' '.join(command)}\n"
            f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )
    if result.stdout.strip():
        print(result.stdout)


def download_ham10000_with_isic_cli(collection_id: str, output_dir: Path) -> None:
    """Download HAM10000 assets via the ISIC CLI."""
    isic_executable = shutil.which("isic")
    if not isic_executable:
        raise FileNotFoundError(
            "isic CLI was not found. Install dependencies from requirements.txt "
            "or install isic-cli manually."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir = output_dir / "images"
    metadata_dir = output_dir / "metadata"
    images_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    # Support multiple CLI generations:
    # - 12.x: isic image download OUTDIR --collections <id> --limit 0
    # - Older attempts retained as fallback variants.
    command_variants = [
        [
            isic_executable,
            "image",
            "download",
            str(output_dir),
            "--collections",
            str(collection_id),
            "--limit",
            "0",
        ],
        [isic_executable, "collection", "download", collection_id, "--output", str(output_dir)],
        [isic_executable, "collections", "download", collection_id, "--output", str(output_dir)],
    ]

    success = False
    errors: list[str] = []
    for command in command_variants:
        try:
            _run_command(command)
            success = True
            break
        except Exception as exc:  # pragma: no cover - defensive fallback path
            errors.append(str(exc))

    if not success:
        joined_errors = "\n\n".join(errors)
        raise RuntimeError(
            "Unable to download dataset via isic CLI. "
            "Please verify your isic-cli version and credentials if required.\n"
            f"Attempt details:\n{joined_errors}"
        )

    print(f"HAM10000 download complete under: {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download HAM10000 dataset resources.")
    parser.add_argument(
        "--collection-id",
        default="212",
        help="ISIC collection ID for HAM10000 (default: 212).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory to store downloaded dataset assets.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    download_ham10000_with_isic_cli(args.collection_id, args.output_dir)


if __name__ == "__main__":
    main()
