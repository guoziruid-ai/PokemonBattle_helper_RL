"""Validate all VGC teams in the default pool or a custom paste directory via local Showdown."""

from __future__ import annotations

import argparse
import sys

from vgc_rl.teams import TeamPool, validate_team_with_showdown


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Gen 9 VGC teams against local Pokemon Showdown.")
    parser.add_argument("--format", default="gen9vgc2025regi", help="Showdown format ID")
    parser.add_argument("--teams-dir", default=None, help="Optional directory of .txt team pastes")
    parser.add_argument("--lang", choices=["zh", "en", "bilingual"], default="bilingual", help="Display language")
    parser.add_argument("--show-roster", action="store_true", help="Print full localized roster details")
    args = parser.parse_args()

    pool = TeamPool.from_paste_directory(args.teams_dir) if args.teams_dir else TeamPool.load_default()
    print(f"Validating {len(pool)} teams against format '{args.format}' (lang={args.lang})...")

    all_ok = True
    for team in pool.teams:
        ok, msg = validate_team_with_showdown(team, battle_format=args.format)
        status = "OK" if ok else "INVALID"
        print(f"  [{status:7s}] {team.team_id} ({team.get_name(args.lang)})")
        if args.show_roster:
            for line in team.describe_roster(args.lang):
                print(f"            {line}")
        if not ok:
            all_ok = False
            for line in msg.splitlines():
                print(f"            {line}")

    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
