"""Launch the Streamlit visual inspector from the repository root."""
from pathlib import Path
import subprocess
import sys


def main():
    app = Path(__file__).resolve().parent / 'src' / 'inspector_app.py'
    command = [sys.executable, '-m', 'streamlit', 'run', str(app), *sys.argv[1:]]
    raise SystemExit(subprocess.call(command, cwd=Path(__file__).resolve().parent))


if __name__ == '__main__':
    main()
