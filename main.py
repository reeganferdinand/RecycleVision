"""
=========================================
Module Name : main.py

Purpose:
Launch the RecycleVision Streamlit
application.

Project:
RecycleVision
=========================================
"""

from pathlib import Path
import subprocess
import sys


# =========================================
# Configuration
# =========================================

APP_FILE = Path(
    "app/streamlit_app.py"
)


# =========================================
# Launch Streamlit
# =========================================

def launch_application():
    """
    Launch the Streamlit application.
    """

    if not APP_FILE.exists():

        raise FileNotFoundError(

            f"\nApplication not found:\n"
            f"{APP_FILE}"

        )

    print("=" * 70)
    print("RECYCLEVISION")
    print("=" * 70)

    print()

    print("Launching Streamlit application...")

    print()

    subprocess.run(

        [

            sys.executable,

            "-m",

            "streamlit",

            "run",

            str(APP_FILE),

        ]

    )


# =========================================
# Main
# =========================================

def main():

    launch_application()


if __name__ == "__main__":

    main()