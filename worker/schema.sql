-- How often each answer was given to each pair. Nothing about who gave it.
CREATE TABLE IF NOT EXISTS totals (
  pair TEXT PRIMARY KEY, a INTEGER NOT NULL DEFAULT 0, b INTEGER NOT NULL DEFAULT 0, unsure INTEGER NOT NULL DEFAULT 0
) WITHOUT ROWID;

-- How many guesses were counted on each day (UTC), for the daily cap.
CREATE TABLE IF NOT EXISTS days (day TEXT PRIMARY KEY, guesses INTEGER NOT NULL) WITHOUT ROWID;
