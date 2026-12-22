"""Bind an ice profile in out/league/profiles to a local recording for playback and export."""

import argparse
from pathlib import Path

from cleanfeed.profiles import register


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("profile", type=Path)
    args = parser.parse_args()
    try:
        register(args.video, args.profile)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Registered {args.profile.name} for {args.video.name}")


if __name__ == "__main__":
    main()
