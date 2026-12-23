# Soccer Playbook

A beginner's football analytics project in Python. It uses free match data and
video to answer questions like:

- **What shape did a team really play?** (not just the formation on the team sheet)
- **What kinds of attacks do they use, and which lead to shots?**
- **Can a computer find and follow players in video?**

The worked example is **France at the 2018 World Cup**, which they won.

![France's average shape in every match](outputs/france_formations_all_matches.png)

---
**[See the interactive page](https://neelpawa12345.github.io/france-belgium-2018)**


## Key findings: France 1-0 Belgium, World Cup semi-final 2018

France won with less of the ball and better chances: 38% possession, but 1.68 expected goals
to Belgium's 0.57. On paper France played 4-2-3-1. On the ball the shape was lopsided, with
Hernandez wide on the left and Matuidi tucked inside him. That
side kept going forward for a few minutes after Umtiti's 51st-minute goal. In the spell after
Belgium brought on Mertens at 60' it stopped: Matuidi's average position on the ball moved
back about 30 m and Hernandez's about 25 m, too much to be chance. Belgium's 4-3-3 worked
like a back three with the ball, because Chadli, the listed right back, played level with
De Bruyne. Chasing the game, Belgium crossed 10 times after the goal and found a teammate
twice.

Is that normal? Across all 64 matches of the tournament, teams defended about 4.4 m deeper when
leading than when level (95% range 2.7 to 6.0). France did so in 5 of the 6 matches they led;
Belgium was the exception, because France pushed up first and only then dropped.

![Average positions before the goal and after the hour](outputs/formation_conclusions_8655.png)

---

## Quick start

```bash
bash run_all.sh
```

That sets up Python the first time, then runs every StatsBomb analysis and chart (a few
minutes). To run the video pipeline as well, give it your recording of the match:

```bash
bash run_all.sh videos/fra_bel_full.mov
```

That reads the TV clock, tracks the key and tactical moments with YOLO, and makes all the
videos (about 30 to 40 minutes on an M4 MacBook). It needs the pitch model from step 4 of
"Setting it up". Then double-click `web/index.html` to open the interactive page.

![Match momentum](outputs/momentum_8655.png)

---

## What's inside

There are nineteen scripts, numbered in the order to run them. Each one starts
with a plain-English explanation of what it does.

| Script | What it does | Main output |
|---|---|---|
| `01_explore_match.py` | Loads one match and prints quick summaries (like SPSS Frequencies) | Printed tables |
| `02_average_formation.py` | Plots where each starter played on average in one match | `formation_france_8658.png` |
| `03_cluster_attacks.py` | Groups one match's attacking moves into types with K-means clustering | `attack_clusters_france_8658.png` |
| `04_detect_players_yolo.py` | Finds and tracks players in normal (side-on) video with YOLO | Marked-up video + CSV |
| `05_team_tournament.py` | A whole tournament: results, starting XIs, player stats, xG chart | 3 CSVs + `france_xg_by_match.png` |
| `06_detect_players_aerial.py` | Finds and tracks players in top-down drone video, using their shadows | Marked-up video + CSV + heatmap |
| `07_tournament_shapes_and_attacks.py` | Scripts 02 and 03 across every match of the tournament | `france_formations_all_matches.png`, `france_attack_clusters_tournament.png` |
| `08_broadcast_yolo.py` | TV-style analysis of broadcast footage: teams by shirt colour, player IDs, ball, live possession. Can also make a highlights reel | Finished mp4 + CSVs + summary (kept on your computer) |
| `09_find_key_moments.py` | Picks a match's key moments (goals, saves, big chances) from StatsBomb and finds them in your video by reading the TV clock | A list of moments for script 08's highlights reel |
| `10_attack_shapes.py` | The shape of every attack at the moment of the shot (who was in the box, how many defenders blocked the lane), for one match and the whole tournament. Optionally checks the video tracking against StatsBomb | `attack_shapes_match_8655.png`, `attack_shapes_france_tendencies.png` + CSV |
| `11_video_formations.py` | Team shape from the TV pictures: both teams' positions at every key moment, back-line height minute by minute, the average shape with and without the ball, and how both teams changed after the first goal | `video_formations_key_moments_fra_bel.png`, `before_after_goal_fra_bel.png` + timeline + CSVs |
| `12_tactical_video.py` | The tactics drawn live on the highlights: the defending back line through the defenders' feet, team areas, an "in the box" count, a top-down tactical board, and the before/after-goal story | Finished mp4 (kept on your computer) |
| `13_space_control_video.py` | Paints who controls the space onto the real grass, with a VAR-style last-defender line, shot cones with xG, YOLO boxes with the players' names, a stat sheet, and an analysis panel with live numbers | Finished mp4 (kept on your computer) |
| `14_tactical_moments.py` | Finds the moments where a tactical decision shows on the pitch (counters, the goal routine, the low block, each substitution) and writes the analysis for each | `tactical_moments_fra_bel.csv` |
| `15_momentum.py` | A FotMob-style momentum chart: who was on top minute by minute, with goals and substitutions marked | `momentum_8655.png` + JSON |
| `16_web_page.py` | Builds the interactive page: camera view, board, ball speed and both formations playing in step for each timing | `web/index.html` + `web/data.js` (kept on your computer) |
| `17_ball_speed.py` | Ball speed from the YOLO tracking, checked pass by pass against StatsBomb | `ball_speed_fra_bel.png` + CSV |
| `18_formation_conclusions.py` | Each team's real shape before the goal and after the hour, and which moves are too big to be chance | `formation_conclusions_8655.png` + CSV |
| `19_linkedin_video.py` | A square video for sharing, drawn only from the project's data: no TV footage | `linkedin_fra_bel.mp4` (kept on your computer) |
| `20_leading_teams.py` | Do teams drop deeper once they lead? Tests all 64 World Cup 2018 matches, comparing each team with itself | `leading_teams_wc2018.png` + JSON |
| `21_getting_into_the_box.py` | How Belgium tried to get into the box, against their other matches, and what a cross, pass or run is worth | `into_the_box_8655.json` |
| `22_player_speeds.py` | How fast the named players ran in the two France counters, from the tracked TV picture | `player_speeds_fra_bel.json` |

`run_all.sh` runs them all in order: see Quick start.

Helper files:

- `config.py` holds the settings you're most likely to change: which match, which team, how many clusters.
- `sb_data.py` downloads StatsBomb data and turns it into tables.
- `requirements.txt` lists the Python packages the project needs.
- `tools/read_text.swift` is a tiny Mac helper that reads text in images (script 09 uses it for the TV clock). It is built automatically.
- `pitch_map.py` turns the TV picture into a top-down pitch in metres (used by script 08's `--radar`).

All results are saved in the `outputs/` folder. The CSV files open in Excel or SPSS.

---

## Setting it up

You need a Mac (or PC) with Python 3.9 or newer. Run these commands in
Terminal, one at a time.

**1. Go to the project folder.** Change the path to wherever the folder is on your computer.

```bash
cd soccer-playbook
```

**2. Create a private Python environment for the project** (a folder called `.venv`).
Packages installed here won't affect anything else on your computer.

```bash
python3 -m venv .venv
```

**3. Install the packages.** This takes a few minutes the first time, because YOLO needs PyTorch (about 700 MB).

```bash
.venv/bin/pip install -r requirements.txt
```

**4. Only for the radar (script 08 `--radar`):** download Roboflow's football pitch model
(`football-pitch-detection.pt`, 134 MB, AGPL-3.0) from the link in their
[roboflow/sports](https://github.com/roboflow/sports/blob/main/examples/soccer/setup.sh) project
and save it as `models/football-pitch-detection.pt`. The file used here had SHA-256
`28f68f7c4056d6d9b137efd2e7ab5f3c494039380c63831649126ced25628b36`. Model files can run code
when loaded, so only use a copy from that official link.

---

## Running the scripts

Run each script with the project's Python. For example:

```bash
.venv/bin/python 01_explore_match.py
```

Scripts 01, 02, 03, 05 and 07 download StatsBomb data the first time.
After that they use the copy saved in the `data/` folder.

The video scripts need a video file:

```bash
.venv/bin/python 04_detect_players_yolo.py videos/your_clip.mp4
```

```bash
.venv/bin/python 06_detect_players_aerial.py videos/your_clip.mp4
```

Put your clips in a `videos/` folder inside the project. That folder is never uploaded to GitHub.

### Script 08: broadcast-style analysis

Script 08 works on TV footage, including a screen recording of a match playing in a
web page (it crops the web page away by itself). Pick a time window with `--start`
and `--duration` (in seconds). For example, Umtiti's goal against Belgium:

```bash
.venv/bin/python 08_broadcast_yolo.py videos/fra_bel_full.mov --start 3325 --duration 135 --name umtiti_goal
```

Leave out `--start` and `--duration` to do the whole video. On an M4 MacBook it runs at
about 30 frames a second, so a full 90-minute match takes about 1.5 hours.

What you get in `outputs/`:

- `broadcast_<name>.mp4`: the finished video, with a title card, coloured rings under each
  player (team colours, yellow for referee/keepers), ID numbers, a ball marker, a live
  possession panel, and a summary card at the end
- `broadcast_<name>_tracks.csv`: every player box in every frame, with team and ID (opens in Excel/SPSS)
- `broadcast_<name>_ball.csv` and `broadcast_<name>_summary.json`: ball positions and headline numbers
- `broadcast_<name>_frames/`: a dozen still snapshots for a quick look

These outputs come from broadcast footage, so they are git-ignored and stay on your computer.
To use script 08 for a different match, edit the `MATCH` settings at the top of the file
(team names, shirt colours, title).

### Script 09: a highlights reel of the key moments

Script 09 picks the moments worth watching (every goal including own goals, every save,
and the biggest chances by xG, with at least four per team and no two clips of the same
attack) from StatsBomb's data, then finds each one in your recording by reading the clock on
the TV scoreboard. Extra time works too; a penalty shoot-out is left out. `--match-id` is the StatsBomb
match (8655 is France v Belgium; script 01 prints the IDs of other matches).

```bash
.venv/bin/python 09_find_key_moments.py videos/fra_bel_full.mov --match-id 8655 --name fra_bel
```

It saves `outputs/key_moments_fra_bel.csv` (one row per moment: caption, start time,
length) and `outputs/key_moments_fra_bel_check.jpg`, a still of every moment so you can
check each is the right one. Then script 08 turns the list into one highlights reel, with a
title card, a short card before each moment and a caption along the bottom:

```bash
.venv/bin/python 08_broadcast_yolo.py videos/fra_bel_full.mov --moments outputs/key_moments_fra_bel.csv --name fra_bel_highlights
```

You can edit the CSV in Excel first to drop a moment, change a caption or make a clip longer.
If two clips overlap, script 08 joins them into one.
Script 09 needs a Mac, because it reads the clock with Apple's built-in text recognition.

### The radar: a top-down map from TV footage

Add `--radar` to script 08 and it draws a mini-map in the corner, with every player as a
dot on a top-down pitch, and writes each player's pitch position in metres (`pitch_x`,
`pitch_y`) into the tracks CSV:

```bash
.venv/bin/python 08_broadcast_yolo.py videos/fra_bel_full.mov --moments outputs/key_moments_fra_bel.csv --radar --name fra_bel_radar
```

The first run scans the video for "keyframes" (a few minutes, then cached). The radar only
appears when the main TV camera is on and the fit is trusted; replays from other cameras
and close-ups have no radar.

### Script 10: attack shapes

```bash
.venv/bin/python 10_attack_shapes.py --moments outputs/key_moments_fra_bel.csv
```

This needs no video: StatsBomb records a freeze frame (every player's position) with each
shot. Add `--video-tracks outputs/broadcast_fra_bel_radar_tracks.csv` to also compare the
radar's positions with StatsBomb's, player by player, in metres.

**How accurate is the radar?** On the France v Belgium highlights, the radar placed players
within **3.2 m** of StatsBomb's positions (median over 64 players at 8 shots; the best shot
was 1.4 m). That includes StatsBomb's own hand-tagging error and the fact that a sprinting
player covers 3 m in half a second. The radar was available for 69% of live frames; the
rest were other camera angles or fast camera moves.

![Video tracking vs StatsBomb at each shot](outputs/attack_video_vs_statsbomb_8655.png)

### Script 11: formations and team shape from the video

```bash
.venv/bin/python 08_broadcast_yolo.py videos/fra_bel_full.mov --start 3050 --fps 5 --no-cards --radar --name fra_bel_2nd_half
```

```bash
.venv/bin/python 11_video_formations.py outputs/broadcast_fra_bel_2nd_half_tracks.csv outputs/broadcast_fra_bel_radar_tracks.csv --clock outputs/key_moments_fra_bel_clock.csv --moments outputs/key_moments_fra_bel.csv --name fra_bel
```

The first command tracks a long stretch of play at 5 frames a second (enough for positions,
and five times quicker; press Ctrl+C whenever you have enough). The second turns the radar
positions into:

- **Key moments:** both teams' positions in the seconds before every big chance, with
  attackers v defenders in the box and the defending back line.
- **Back line minute by minute:** how far each team's defence stood from its own goal.
- **Average shape** with and without the ball, and the closest common formation.
- **Before v after the first goal:** possession, where each team won the ball back, crosses,
  shots, xG and counter-attacks (from StatsBomb), next to the back line from the video.

The TV camera follows the ball, so usually only 3 to 5 players of each team are on screen.
The script learns a 10-player "template" of each team's shape and slides it onto the players
it can see, which also gives a rough guess of where the off-screen players were. On made-up
test data with a wide view it found the right formation every time and the back line to
within about 2 m, but this broadcast's camera is zoomed in so tight (about 20 m of the pitch
at a time) that the average shapes come out squashed front-to-back. Treat the formation
names as rough (script 18 answers that question properly). Back-line heights are only counted
when the camera can see the grass behind the deepest defender.

What it showed for France v Belgium (minutes 20 to 80 plus the key moments):

- After Umtiti scored, France's back line dropped from about 31 m to 27 m from their own
  goal. Belgium's stayed where it was, at about 34 to 35 m.
- Umtiti's winner came from a corner with 3 French players against 8 Belgians in the box.
- Belgium's headed chances (Lukaku 48', Fellaini 65') came against a French back line
  about 15 to 17 m from goal, right on the edge of the box.
- Without the ball Belgium came out as a 4-3-3, the same as StatsBomb lists.

![Both teams' shape at each key moment](outputs/video_formations_key_moments_fra_bel.png)

**How the match changed after Umtiti's goal (51').**

- *Before the goal* Belgium had more of the ball (61% of the passes) but France made the
  chances: 12 shots and 1.09 xG against 4 shots and 0.31 xG. StatsBomb
  tags only two of France's attacks in this spell as counters, so it was not a
  counter-attacking plan.
- *After the goal* France dropped a little deeper (31 m to 27 m on the video). Their share of the passes fell to 34% and their pass accuracy
  from 86% to 76%.
- Belgium defended further forward: their pressures, tackles and recoveries came 49 m from
  their own goal on average, instead of 34 m. They crossed 10 times instead of 6, but only 2 of those 10 crosses found a
  teammate. With 66% of the passes they managed just 0.26 xG in 46 minutes.
- *What Belgium could have done better:* crossing into a box full of tall French defenders
  (Varane, Umtiti) was the lowest-percentage option, and Lukaku touched the ball less after
  the goal (41 actions before, 30 after). More combinations through the middle and
  cut-backs from the byline would have tested France more.

![How the match changed after the goal](outputs/before_after_goal_fra_bel.png)

### Script 12: the tactics drawn on the video

```bash
.venv/bin/python 12_tactical_video.py videos/fra_bel_full.mov --radar-summary outputs/broadcast_fra_bel_radar_summary.json --tracks outputs/broadcast_fra_bel_radar_tracks.csv --extra-tracks outputs/broadcast_fra_bel_2nd_half_tracks.csv --moments outputs/key_moments_fra_bel.csv --clock outputs/key_moments_fra_bel_clock.csv --story outputs/before_after_goal_fra_bel.csv --name fra_bel_tactical
```

This replays the radar highlights and draws the tactics on top, like a TV analyst:

- **On the picture:** the defending team's back line, drawn through the defenders' feet with
  its distance from goal; each team's area shaded; a live "in the box: 3 FRA v 8 BEL" count.
- **Tactical board:** a top-down view of the attacking half in the corner, with both teams,
  the back line joined up, and rings for where the off-screen players probably were.
- **The story:** a caption with how the game was going before or after the goal, a "how the
  game changed" card when the goal goes in, and a summary of what the tactics showed at the end.

It uses the positions script 08 already saved, so no detection runs and a four-minute reel
takes under two minutes. Add `--only 6` to draw just one moment as a quick test.

### Scripts 14 and 13: the tactical moments, analysed on the video

```bash
.venv/bin/python 14_tactical_moments.py --match-id 8655 --clock outputs/key_moments_fra_bel_clock.csv --name fra_bel
```

```bash
.venv/bin/python 08_broadcast_yolo.py videos/fra_bel_full.mov --moments outputs/tactical_moments_fra_bel.csv --radar --no-cards --name fra_bel_tactics
```

```bash
.venv/bin/python 13_space_control_video.py videos/fra_bel_full.mov --radar-summary outputs/broadcast_fra_bel_tactics_summary.json --tracks outputs/broadcast_fra_bel_tactics_tracks.csv --moments outputs/tactical_moments_fra_bel.csv --clock outputs/key_moments_fra_bel_clock.csv --name fra_bel_space
```

Script 14 picks the moments where a decision shows on the pitch, not just the shots:
counter-attacks, the goal's set-piece routine, the leading team's low block, and every
substitution before the 90th minute (shown by a chance the substitute set up, or the first
proper attack after it). It writes an analysis line for each, using the lineup to say who
came on in which position. Script 08 tracks those clips, and script 13 draws them:

- **Space control on the grass.** Each player gives two positions per frame (pixels and
  metres), which is enough to rebuild the camera view (a homography) for that frame. Every
  patch of grass near a player is tinted in the colour of the team that is closer to it.
- **VAR-style last-defender line** across the full width of the pitch.
- **Shot cones** from StatsBomb's shot spot to the posts, with xG and defenders in the way.
- **Live ball speed.** The ball is ringed where YOLO sees it, with its trail over the last
  second, its speed in km/h and the fastest speed in the clip. The speed disappears when the
  ball is in the air, because the camera maths only works on the ground.
- **YOLO boxes with the players' names.** YOLO only knows "a person", so the names come from
  the shirt numbers in close-up crops of every box, noting where the tracker slid from
  one player to another. The list is `outputs/player_names_fra_bel.csv`. About 99% of the
  player boxes have a name; the rest are left blank. As a check, wherever StatsBomb logs a
  clear touch, the nearest box had the same name 51 times out of 53. The list only fits this
  one tracking run: if you track the match again, the box numbers can change.
- **An analysis panel** with what is happening tactically, with live numbers from the
  video: the back line's distance from goal, players in the box, the share of the space.
- **A stat sheet** at the start, from StatsBomb's events. Other stats sites agree on shots
  (19 v 9), corners (4 v 5) and pass accuracy (82% v 88%). They differ on Belgium's shots on
  target (3 or 4, against 2 here) and possession (64%, against 62% here).

**What the substitutions did (France v Belgium):**

- *60', Mertens (right wing) for Dembélé (central midfield):* Belgium swapped a midfielder for
  a winger to chase the game. In the 9 minutes before, they crossed 0 times with 0.01 xG; in
  the 20 minutes after, 8 crosses and 0.23 xG, including Mertens' cross for Fellaini's 65'
  header, Belgium's best chance after the goal.
- *80', Carrasco for Fellaini:* Belgium took off their best header of the ball while still
  relying on crosses. After it: 1 cross, nothing into the box, 0.02 xG.
- *85', Nzonzi (midfield) for Giroud (striker) and Tolisso for the injured Matuidi:* France
  swapped a striker for a midfielder to close the game. Belgium's xG after it: 0.00.

### Script 15: match momentum

```bash
.venv/bin/python 15_momentum.py --match-id 8655
```

Like FotMob's momentum chart, but with numbers you can check: each minute's threat is
10 × xG, plus 1 for every completed pass or carry into the box, plus 0.25 for every one into
the final third. The bar is France's threat minus Belgium's, smoothed over the last few
minutes. For France v Belgium it shows France on top for most of the first half, Belgium
pressing just before the goal, and Belgium's spell after Mertens came on at 60'.

### Script 16: the interactive web page

```bash
.venv/bin/python 16_web_page.py --tracks outputs/broadcast_fra_bel_tactics_tracks.csv --summary outputs/broadcast_fra_bel_tactics_summary.json --moments outputs/tactical_moments_fra_bel.csv --clock outputs/key_moments_fra_bel_clock.csv --match-id 8655
```

Add `--video videos/fra_bel_full.mov` to include the real clips. Then double-click
`web/index.html`. The momentum chart is the menu: pick a timing and everything plays in step.

- **Camera view, two ways.** *Computer view* is redrawn from the data alone: YOLO's boxes with
  the players' names, the ball with its trail and speed, and the pitch lines put back where the
  camera saw them. *TV footage* is the real clip with the same drawings on top.
- **The board from above**, with the space each team controls, the back line, and a dashed
  outline of how much of the pitch the camera can see.
- **The ball's speed as the timeline.** Drag along the trace to move through the clip, or play
  it at half or quarter speed.
- **Both formations** around that minute. The players glide from one timing to the next.

The figures, stands and goals in the computer view are illustrations. Positions, boxes and
pitch lines come from the tracking.

**Putting it online:** upload `web/index.html` and `web/data.js` only. Never upload `web/clips/`:
match footage is copyrighted. Both are git-ignored, and the page hides the TV button without them. Visitors get a
button that opens FIFA's own 10-minute video instead, at the right moment for the goal, 65' and 81'.
FIFA blocks that video from playing inside other sites, so it opens on YouTube.

### Script 17: ball speed from YOLO

```bash
.venv/bin/python 17_ball_speed.py outputs/broadcast_fra_bel_tactics_ball.csv outputs/broadcast_fra_bel_radar_ball.csv outputs/broadcast_fra_bel_2nd_half_ball.csv --clock outputs/key_moments_fra_bel_clock.csv
```

The ball's position in metres, frame by frame, gives its speed. To see if that can be trusted,
148 ground passes were matched to StatsBomb's own length and duration: the two speeds were
typically within 6 km/h (correlation 0.68), with YOLO tending to read low. It only works along
the ground, because the camera maths assumes the ball is on the grass. The live read-out in the
videos also drops any run of frames above 75 km/h: checked by eye, those were falling balls.

![Ball speed: YOLO v StatsBomb](outputs/ball_speed_fra_bel.png)

### Script 18: formations before the goal and after the hour

```bash
.venv/bin/python 18_formation_conclusions.py --match-id 8655
```

Average positions on the ball, from StatsBomb, so every player counts and not just those on
screen. Each move gets a 95% range by re-drawing the player's own actions 2,000 times. France
had few touches from 59' to 84' (9 to 19 each), so the direction is clear but the exact metres
are not. A player's position on the ball is also not where he stood when defending.

### Script 19: a video you can share, and putting the page online

Match footage is copyrighted, so keep the videos from scripts 08, 12 and 13 to yourself.
`19_linkedin_video.py` makes a square one from the project's own data instead. To put
the web page online, see script 16.

### Changing the team or match

Open `config.py` and edit:

- `TEAM`: the team name exactly as StatsBomb spells it, e.g. `"Croatia"` or `"England"`
- `MATCH_ID`: the match for scripts 01–03. Script 01 prints the IDs of other matches.
- `COMPETITION_ID` / `SEASON_ID`: which competition (43 / 3 is the 2018 World Cup)
- `N_CLUSTERS`: how many attack types to split moves into

---

### Scripts 20 to 22: from one match to a finding

**Script 20: do leading teams drop deeper?** One match can't show a habit, so this uses all 64
matches of the 2018 World Cup. Each team is compared with itself in the same match, level
against leading, allowing for how teams change as a game goes on.

- Teams defended **4.4 m deeper** when leading (95% range 2.7 to 6.0), and it started within
  the first ten minutes.
- France defended deeper in **5 of the 6** matches they led. Belgium was the exception: they
  defended 37 m from goal before scoring, 60 m for the eight minutes after (only 17 actions),
  then 32 m once Mertens came on. Over the match that cancels out.
- Part of the drop is the losing team pushing them back, not a choice.

![Leading teams](outputs/leading_teams_wc2018.png)

**Script 21: what could Belgium have done better?** Their best spell came with Mertens and
Fellaini on together: 11 attempts to get into the box in 20 minutes, 0.23 xG. After Fellaini
went off it was 3 in 16 minutes, 0.02 xG. France also made changes then, so this shows what
happened, not why.

*A trap worth knowing.* Runs into the box looked nearly twice as valuable as crosses (0.055 xG
an attempt against 0.031). But a failed cross is counted and a failed run isn't, because it
never reaches the box. Counting balls lost on the run near the box, runs drop to 0.017. So the
data doesn't support "Belgium should have crossed less".

**Script 22: running speeds.** Mbappé reached about 30 km/h in the 36' counter and 26 in the
90+3' one; Tolisso led the last one at about 33. When the camera swings, everyone seems to
speed up at once, so the change shared by the other players is taken off. On nine runs with
the ball, the average speed was typically within 4 to 5 km/h of StatsBomb's figures.

## Key ideas, in plain English

**Event data.** StatsBomb records every pass, shot, tackle and carry in a match, with
where it happened on a 120 × 80 pitch. One match has about 3,000 events.

**Average position.** For each player, take the mean x and y of everything they did on
the ball. Plotted together, those dots show the team's real shape. We stop at the first
substitution so it's the same eleven players throughout.

**Attacking sequence.** One spell of possession where the team made at least 3 passes,
carries or shots. Each sequence is described by a few numbers: where it started and
ended, how many actions, how long it took, how far forward it went and how wide it spread.

**K-means clustering.** The same method as SPSS *Analyze → Classify → K-Means Cluster*.
It puts similar sequences into groups. The features are standardised first (z-scores)
so that seconds and metres count equally. Script 03 also prints silhouette scores, which
help choose the number of groups: closer to 1 means better-separated groups.

**xG (expected goals).** How likely a shot was to go in, from 0 to 1, based on thousands of
similar shots. Adding up a team's xG says how many goals their chances were "worth".

**YOLO.** A ready-trained computer-vision model that draws boxes around things it
recognises in an image, such as "person" and "sports ball". Video is just many images in a row.
*Tracking* links the boxes from frame to frame so each player keeps an ID number.

**Team colours (script 08).** For every player, take the average colour of the middle of
their shirt, ignoring grass-green pixels. K-means groups those colours into clusters; the
two that best match the kit colours you give (e.g. "navy" and "red") become the teams.
Anyone far from both, like the referee or a goalkeeper, is "other". Each player's team is a
running vote over many frames, so one bad frame doesn't flip them.

**Possession from video (script 08).** When the ball is within about half a player's height
of someone's feet, that player's team "has" it, and keeps it for up to 3 seconds after the
last touch. It's a rough estimate: the ball is often hidden, and keepers count as "other".

**Reading the TV clock (script 09).** StatsBomb says *when* something happened in match
time (e.g. 21:00), but your recording has its own timeline, with pre-match build-up, the
half-time break and any buffering. So the script reads the scoreboard clock every 10 seconds
of video and, for each moment, uses the nearest reading. TV clocks stop at 45:00 and 90:00
during added time, so added-time moments are counted on from when the clock reached 90:00.

**Homography (the radar).** A TV camera looks at the pitch at an angle. A homography is a
3 × 3 matrix that undoes that angle, turning any pixel on the grass into a spot on a flat
pitch in metres. `pitch_map.py` finds one for each frame in four steps: (1) a pitch-landmark
model marks box corners, penalty spots and so on for a first guess; (2) the painted white
lines are found and the guess is nudged until a drawing of a real 105 × 68 m pitch sits on
them; (3) the main camera never moves, only turns and zooms, so a library of perfectly
fitted wide shots ("keyframes") is matched by the stadium background to lock on after a
camera cut; (4) between frames, the camera's small movement is followed and the fit
re-checked. A fit is only used if the lines match *and* all the visible grass lands on the
pitch, so it can't "cheat".

**Freeze frames (script 10).** With every shot, StatsBomb notes where every visible player
was. From that we count attackers and defenders in the box and defenders standing in the
shooting lane (the triangle between the ball and the posts).

**Why script 06 doesn't use YOLO.** From directly above, a player is a tiny dot, and YOLO
(trained on side-on photos) finds almost nobody. But on a sunny day each player casts a
long, thin, dark shadow on bright grass, so plain image processing finds them reliably.

---

## Example results (France, 2018 World Cup)

![France xG by match](outputs/france_xg_by_match.png)

- Griezmann and Mbappé scored 4 goals each. Only four players started all 7 games:
  Griezmann, Hernández, Varane and Kanté.
- France were listed as 4-2-3-1 in most games, but the average positions show Matuidi
  pushing up the left, which made them lopsided.
- Of 439 attacking moves, long patient build-ups were rare in the knockout games (2–7%
  of moves in most of them). France mostly attacked directly from deep.

![France attack types](outputs/france_attack_clusters_tournament.png)

- At the moment of a shot, France had on average 2.9 players in the box against 4.9
  defenders. Australia packed the box hardest (6.5 defenders per shot).
- France's goals came with 0.2 defenders in the shooting lane on average, against 0.9 for
  all their shots: they scored when they found a clear lane, not by crowding the box.

![France attacking shape at the moment of the shot](outputs/attack_shapes_france_tendencies.png)

---

## Limitations

- **Small samples.** One match gives about 50 attacking sequences, enough to explore
  but not to draw firm conclusions. Script 07 pools the whole tournament for this reason.
- **Data quirks.** StatsBomb occasionally labels a position oddly, e.g. Griezmann at
  right wing-back against Argentina.
- **Video detection is basic.** In scripts 04 and 06, YOLO's "person" also catches referees and
  fans, and nobody is split into teams. Script 08 fixes both, but it still misses the ball
  in roughly a quarter to a third of frames, and player IDs restart at every camera cut, so an
  ID is not a shirt number. The shadow method in 06 needs sunshine, misses players in shade, and can
  give a fast player a new ID.
- **Video possession is an estimate.** It is based on who is nearest the ball on screen.
  Replays (spotted because the TV scoreboard disappears) and close-ups are left out, and it
  won't match official figures exactly. Now and then a steward right next to the pitch
  gets a yellow "other" ring.
- **Diving or lying players are often missed.** The general YOLO model learned "person"
  mostly from people standing up, so a keeper mid-dive may get no ring.
- **Highlights reels have no sound yet**, and script 09 only works on Macs (it uses Apple's
  text recognition to read the clock) and on footage that shows a TV scoreboard.
- **Formations from TV footage are rough.** The camera shows only part of the pitch, so
  scripts 11 and 12 have to guess where the off-screen players are (the rings), and
  script 13 only paints the space near players it can see.
- **The radar only works for the main TV camera.** Replays and other camera angles get no
  radar, and in fast camera moves the fit can drop out for a moment. Positions come from
  the bottom of each player's box, so a jumping or falling player is placed slightly off.

## Possible next steps

1. Use footage from a wider "tactical" camera (it shows most of the pitch at once), so
   script 11's formations are no longer squashed.
2. Fine-tune YOLO on football footage, for better ball, keeper and referee detection.
3. Read shirt numbers automatically (for these seven clips it was done by eye from crops).
4. Teach the pitch model this stadium's other camera angles, so replays get a radar too.

---

## Data and credits

- **Match data:** [StatsBomb Open Data](https://github.com/statsbomb/open-data), free for
  non-commercial use. Please credit StatsBomb if you share results, and follow their
  [user agreement](https://github.com/statsbomb/open-data/blob/master/LICENSE.pdf).
- **Object detection:** [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- **Tracking and drawing helpers:** [supervision](https://github.com/roboflow/supervision) by Roboflow.
- **Pitch drawing:** [mplsoccer](https://github.com/andrewRowlinson/mplsoccer).
- **Video reading/writing:** [FFmpeg](https://ffmpeg.org), via [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg).
- **Pitch landmarks:** the football pitch model from Roboflow's [sports](https://github.com/roboflow/sports) project (AGPL-3.0), trained on DFL Bundesliga footage.
- **Test video:** free stock clips from [Mixkit](https://mixkit.co/free-stock-video/soccer-field/),
  used locally under the Mixkit Stock Video Free License and not included in this repository.
  Match footage from TV is copyrighted, so don't upload it.
