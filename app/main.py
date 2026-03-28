"""Entry point for the AI Facial Reaction Detector."""

import sys
import os

# Ensure the project root is importable regardless of how this script is invoked
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.ui import App


def main():
    print("Starting AI Facial Reaction Detector...")
    app = App()
    app.run()


if __name__ == "__main__":
    main()
