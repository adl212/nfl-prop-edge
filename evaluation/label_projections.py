"""Join completed PrizePicks projections to NFL box scores and create result labels."""

import argparse
import math
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, for the imports below
from shared.project_paths import LABELS_CSV, PROJECTIONS_CSV  # noqa: E402

DEFAULT_INPUT = PROJECTIONS_CSV
DEFAULT_OUTPUT = LABELS_CSV

TEAM_NAME_TO_ABBR = {
    "49ers": "SF",
    "Bears": "CHI",
    "Bengals": "CIN",
    "Bills": "BUF",
    "Broncos": "DEN",
    "Browns": "CLE",
    "Buccaneers": "TB",
    "Cardinals": "ARI",
    "Chargers": "LAC",
    "Chiefs": "KC",
    "Colts": "IND",
    "Commanders": "WAS",
    "Cowboys": "DAL",
    "Dolphins": "MIA",
    "Eagles": "PHI",
    "Falcons": "ATL",
    "Giants": "NYG",
    "Jaguars": "JAX",
    "Jets": "NYJ",
    "Lions": "DET",
    "Packers": "GB",
    "Panthers": "CAR",
    "Patriots": "NE",
    "Raiders": "LV",
    "Rams": "LA",
    "Ravens": "BAL",
    "Saints": "NO",
    "Seahawks": "SEA",
    "Steelers": "PIT",
    "Texans": "HOU",
    "Titans": "TEN",
    "Vikings": "MIN",
    "Washington Football Team": "WAS",
}

DIRECT_TARGETS = {
    "Pass Yards": "passing_yards",
    "Pass Attempts": "attempts",
    "Pass Completions": "completions",
    "Pass TDs": "passing_tds",
    "INT": "passing_interceptions",
    "Rush Yards": "rushing_yards",
    "Rush Attempts": "carries",
    "Rush TDs": "rushing_tds",
    "Receiving Yards": "receiving_yards",
    "Receptions": "receptions",
    "Rec Targets": "targets",
    "Rec TDs": "receiving_tds",
    "Fantasy Score": "fantasy_points_ppr",
    "FG Made": "fg_made",
    "Sacks Taken": "sacks_suffered",
}

COMBINED_TARGETS = {
    "Pass+Rush Yds": ("passing_yards", "rushing_yards"),
    "Rush+Rec Yds": ("rushing_yards", "receiving_yards"),
    "Anytime TDs": ("rushing_tds", "receiving_tds"),
}

DERIVED_TARGETS = {
    "Completion Percentage",
    "Rush Yards Per Carry",
    "Kicking Points",
    "Passer Rating",
}


def _text(value):
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


TEAM_ALIASES = {"JAC": "JAX", "LAR": "LA", "WSH": "WAS"}  # PrizePicks codes -> nflverse codes


def _team_abbreviation(value):
    team = _text(value)
    if not team:
        return ""
    code = TEAM_NAME_TO_ABBR.get(team, team.upper())
    return TEAM_ALIASES.get(code, code)


def normalize_player_name(name):
    tokens = re.sub(r"[^a-z0-9 ]", " ", _text(name).lower()).split()
    suffixes = {"jr", "sr", "ii", "iii", "iv", "v"}
    return "".join(token for token in tokens if token not in suffixes)


def _date_key(value):
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.date().isoformat()


def _number(row, column):
    if column not in row:
        return None
    value = pd.to_numeric(row[column], errors="coerce")
    if pd.isna(value):
        return None
    return float(value)


def _sum_columns(row, columns):
    values = [_number(row, column) for column in columns]
    if any(value is None for value in values):
        return None
    return sum(values)


def actual_stat_for_market(row, market):
    """Return (actual, status) for a supported box-score market."""
    if market in DIRECT_TARGETS:
        column = DIRECT_TARGETS[market]
        if column not in row:
            return None, "stat_column_unavailable"
        actual = _number(row, column)
        return (actual, "labeled") if actual is not None else (None, "actual_stat_unavailable")

    if market in COMBINED_TARGETS:
        columns = COMBINED_TARGETS[market]
        if any(column not in row for column in columns):
            return None, "stat_column_unavailable"
        actual = _sum_columns(row, columns)
        return (actual, "labeled") if actual is not None else (None, "actual_stat_unavailable")

    if market == "Completion Percentage":
        columns = ("completions", "attempts")
        if any(column not in row for column in columns):
            return None, "stat_column_unavailable"
        completions, attempts = (_number(row, column) for column in columns)
        if completions is None or attempts is None or attempts == 0:
            return None, "actual_stat_unavailable"
        return completions / attempts * 100, "labeled"

    if market == "Rush Yards Per Carry":
        columns = ("rushing_yards", "carries")
        if any(column not in row for column in columns):
            return None, "stat_column_unavailable"
        rushing_yards, carries = (_number(row, column) for column in columns)
        if rushing_yards is None or carries is None or carries == 0:
            return None, "actual_stat_unavailable"
        return rushing_yards / carries, "labeled"

    if market == "Kicking Points":
        columns = ("fg_made", "pat_made")
        if any(column not in row for column in columns):
            return None, "stat_column_unavailable"
        fg_made, pat_made = (_number(row, column) for column in columns)
        if fg_made is None or pat_made is None:
            return None, "actual_stat_unavailable"
        return fg_made * 3 + pat_made, "labeled"

    if market == "Passer Rating":
        columns = ("attempts", "completions", "passing_yards", "passing_tds", "passing_interceptions")
        if any(column not in row for column in columns):
            return None, "stat_column_unavailable"
        attempts, completions, yards, touchdowns, interceptions = (
            _number(row, column) for column in columns
        )
        if any(value is None for value in (attempts, completions, yards, touchdowns, interceptions)):
            return None, "actual_stat_unavailable"
        if attempts == 0:
            return None, "actual_stat_unavailable"
        denominator = attempts
        components = [
            ((completions / denominator) - 0.3) * 5,
            ((yards / denominator) - 3) * 0.25,
            (touchdowns / denominator) * 20,
            2.375 - (interceptions / denominator) * 25,
        ]
        rating = sum(min(max(component, 0), 2.375) for component in components) / 6 * 100
        return rating, "labeled"

    if market in DERIVED_TARGETS:
        return None, "stat_column_unavailable"
    return None, "unsupported_market"


def _schedule_lookup(schedules):
    lookup = {}
    for row in schedules.to_dict("records"):
        key = (
            _date_key(row.get("gameday")),
            _team_abbreviation(row.get("away_team")),
            _team_abbreviation(row.get("home_team")),
        )
        if key[0] is not None and key[1] and key[2]:
            lookup.setdefault(key, []).append(row)
    return lookup


def _player_lookup(player_stats):
    lookup = {}
    required = {"game_id", "team", "player_display_name"}
    if not required.issubset(player_stats.columns):
        missing = sorted(required - set(player_stats.columns))
        raise ValueError(f"nflreadpy player stats are missing required columns: {missing}")

    for row in player_stats.to_dict("records"):
        key = (
            _text(row.get("game_id")),
            _team_abbreviation(row.get("team")),
            normalize_player_name(row.get("player_display_name")),
        )
        if all(key):
            lookup.setdefault(key, []).append(row)
    return lookup


def label_projections(projections, schedules, player_stats):
    """Attach finalized box-score outcomes, preserving unresolved projection rows."""
    required = {
        "player_name",
        "line_score",
        "stat_type",
        "game_start_time",
        "away_team",
        "home_team",
    }
    if not required.issubset(projections.columns):
        missing = sorted(required - set(projections.columns))
        raise ValueError(
            f"projections.csv is missing {missing}; regenerate it with kaggle_pipeline/step2_push_projections.py --dry-run "
            "to include game matchup and kickoff fields."
        )
    if "team_abbreviation" not in projections.columns and "team" not in projections.columns:
        raise ValueError("projections.csv needs a team_abbreviation or team column.")

    result = projections.copy()
    result["nfl_game_id"] = pd.NA
    result["nfl_player_id"] = pd.NA
    result["nfl_season"] = pd.NA
    result["nfl_week"] = pd.NA
    result["game_status"] = "unknown"
    result["actual_stat"] = pd.NA
    result["actual_side"] = pd.NA
    result["over_hit"] = pd.NA
    result["under_hit"] = pd.NA
    result["label_status"] = "pending"

    schedules_by_matchup = _schedule_lookup(schedules)
    players_by_game = _player_lookup(player_stats) if not player_stats.empty else {}

    for index, projection in result.iterrows():
        game_date = _date_key(projection.get("game_start_time"))
        away = _team_abbreviation(projection.get("away_team"))
        home = _team_abbreviation(projection.get("home_team"))
        team = _team_abbreviation(
            projection.get("team_abbreviation", projection.get("team"))
        )
        if game_date is None or not away or not home or not team:
            result.at[index, "label_status"] = "missing_game_context"
            continue

        schedule_rows = schedules_by_matchup.get((game_date, away, home), [])
        if not schedule_rows:
            result.at[index, "label_status"] = "schedule_match_not_found"
            continue
        if len(schedule_rows) != 1:
            result.at[index, "label_status"] = "schedule_match_ambiguous"
            continue

        game = schedule_rows[0]
        nfl_game_id = _text(game.get("game_id"))
        result.at[index, "nfl_game_id"] = nfl_game_id
        result.at[index, "nfl_season"] = game.get("season")
        result.at[index, "nfl_week"] = game.get("week")

        home_score = _number(game, "home_score")
        away_score = _number(game, "away_score")
        if home_score is None or away_score is None:
            result.at[index, "game_status"] = "not_final"
            result.at[index, "label_status"] = "game_not_final"
            continue
        result.at[index, "game_status"] = "final"

        market = _text(projection.get("stat_type"))
        if market not in DIRECT_TARGETS and market not in COMBINED_TARGETS and market not in DERIVED_TARGETS:
            result.at[index, "label_status"] = "unsupported_market"
            continue

        if team not in {away, home}:
            result.at[index, "label_status"] = "team_not_in_matchup"
            continue

        player_key = (nfl_game_id, team, normalize_player_name(projection.get("player_name")))
        candidates = players_by_game.get(player_key, [])
        candidates_by_id = {
            _text(candidate.get("player_id")): candidate
            for candidate in candidates
            if _text(candidate.get("player_id"))
        }
        if not candidates_by_id:
            result.at[index, "label_status"] = "player_stats_not_found"
            continue
        if len(candidates_by_id) != 1:
            result.at[index, "label_status"] = "player_match_ambiguous"
            continue

        result.at[index, "nfl_player_id"] = next(iter(candidates_by_id))
        actual, status = actual_stat_for_market(next(iter(candidates_by_id.values())), market)
        if status != "labeled":
            result.at[index, "label_status"] = status
            continue

        line = _number(projection, "line_score")
        if line is None:
            result.at[index, "label_status"] = "line_score_unavailable"
            continue

        result.at[index, "actual_stat"] = actual
        if math.isclose(actual, line, rel_tol=0.0, abs_tol=1e-9):
            result.at[index, "actual_side"] = "push"
            result.at[index, "over_hit"] = pd.NA
            result.at[index, "under_hit"] = pd.NA
        elif actual > line:
            result.at[index, "actual_side"] = "over"
            result.at[index, "over_hit"] = True
            result.at[index, "under_hit"] = False
        else:
            result.at[index, "actual_side"] = "under"
            result.at[index, "over_hit"] = False
            result.at[index, "under_hit"] = True
        result.at[index, "label_status"] = "labeled"

    return result


def _seasons_for_projections(projections):
    seasons = set()
    for value in projections["game_start_time"]:
        parsed = pd.to_datetime(value, errors="coerce")
        if not pd.isna(parsed):
            seasons.add(int(parsed.year))
            seasons.add(int(parsed.year) - 1)
    return sorted(season for season in seasons if season > 1900)


def load_nfl_tables(projections):
    """nflverse schedules for the projections' seasons, and weekly player stats for the games that are final."""
    try:  # Norton's SSL scanning re-signs HTTPS; the Windows certificate store trusts it, Python's bundle does not
        import truststore
        truststore.inject_into_ssl()
    except ImportError:
        pass
    import nflreadpy as nfl

    schedule_seasons = _seasons_for_projections(projections)
    if not schedule_seasons:
        raise ValueError("No usable game_start_time values found in the projections.")
    schedules = pd.DataFrame(nfl.load_schedules(seasons=schedule_seasons).to_dicts())
    matched_games = set()
    schedule_lookup = _schedule_lookup(schedules)
    for projection in projections.to_dict("records"):
        key = (
            _date_key(projection.get("game_start_time")),
            _team_abbreviation(projection.get("away_team")),
            _team_abbreviation(projection.get("home_team")),
        )
        for game in schedule_lookup.get(key, []):
            if _number(game, "home_score") is not None and _number(game, "away_score") is not None:
                matched_games.add((_text(game.get("game_id")), int(game["season"])))
    if matched_games:
        player_seasons = sorted({season for _, season in matched_games})
        player_stats = pd.DataFrame(
            nfl.load_player_stats(seasons=player_seasons, summary_level="week").to_dicts()
        )
    else:
        player_stats = pd.DataFrame()
    return schedules, player_stats


def main():
    parser = argparse.ArgumentParser(
        description="Label PrizePicks projections with completed nflreadpy player stats."
    )
    parser.add_argument("--projections", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    input_path = args.projections.resolve()
    output_path = args.output.resolve()
    if input_path == output_path:
        raise ValueError("Output path must differ from the projections input path.")
    if not input_path.is_file():
        raise FileNotFoundError(f"Projection input file not found: {input_path}")

    projections = pd.read_csv(input_path)
    schedules, player_stats = load_nfl_tables(projections)
    labeled = label_projections(projections, schedules, player_stats)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labeled.to_csv(output_path, index=False)
    print(f"Saved {len(labeled):,} projections to {output_path}")
    print("Label statuses:")
    print(labeled["label_status"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
