# Better plans first (28 December 2026)

Every plan the app shows passes the checks: rooms that fit together, a door to every room, windows, a way through the halls. But a plan can
pass them and still be a poor one. An audit of every valid plan for 60 made-up requests (seed 610000) found four things the app never said:

| Of the 178 plans the app would have shown | |
|---|---|
| Two doors hit each other when both are open | 104 |
| A room has no space for a piece it can't do without (this was shown in red, except for a garage without a car) | 84 |
| A bedroom is larger than the living room (in real homes: 5 of 223) | 38 |
| The garage is too small for a car | 16 of 20 garages |

The neural network was not the main reason. The code around it was:

- **Doors.** Every door chose its own best way to open and never looked at the others.
- **Bedrooms.** The model drew the sizes right in 94 % of the plans. The step that swaps room names to get sensible halls then gave the largest room to a bedroom.
- **Garages.** The model is told how large each room should be, and the garage was made smaller together with the home: 11.7 m² in the middle, 19.2 m² in real homes.

## What changed

1. All doors of a home are hung together (`src/v2/doors.py`): each still prefers the smaller room and a hinge at a corner, but no two may hit each other.
2. A door is turned the other way when a room only then gets something it can't do without, as in a small bathroom whose door opens into the hall.
3. After the names are swapped, a larger room becomes the living room if the routes stay as good (`src/v2/routes.py`). No valid plan is lost by this.
4. A garage keeps a real garage's size, up to 30 % of the home (`src/v2/sample.py`).
5. A second bathroom without space for a shower is called a toilet. Three of four second bathrooms in real homes are smaller than 2.2 m². The largest bathroom never becomes a toilet.
6. The best four of all plans found are shown, the best first. Until now it was the first four. If fewer than four have nothing wrong, up to 16 more are drawn.
7. The page says what is still wrong: rooms without space, doors that hit each other, a small living room.

"Nothing wrong" means here: no room lacks a piece it can't do without, no two doors hit each other, and no bedroom is larger than the living room.
It doesn't say that the plan is a good one. By the first two rules, with our doors and our furniture, 45 of 60 real homes (75 %) have nothing wrong.

## Target, written before the new requests were drawn

The rules are now fixed and measured once, on 60 new requests (seed 620000). Older code (`124539f`) and this code finish the same drawings
(`scripts/v2_flaws.py`, `scripts/v2_flaws_report.py`).

- at least **60 %** of the plans shown have nothing wrong, and at least **75 %** of the first plans;
- doors hit each other in at most **5 %** of the plans shown;
- a bedroom is larger than the living room in at most **15 %** of the plans shown;
- not one valid plan fewer than with the older code on the same drawings;
- at most **20 %** more drawings per request, on average.

## Result (28 December 2026, run once)

| 60 new requests, 369 valid plans in 1,920 drawings | Older code | This code | Target | |
|---|---|---|---|---|
| Plans shown with nothing wrong | 31 of 176 (17.6 %) | 103 of 175 (58.9 %) | 60 % | **missed** |
| First plans with nothing wrong | 11 of 58 (19.0 %) | 42 of 58 (72.4 %) | 75 % | **missed** |
| Plans in which doors hit each other | 100 (56.8 %) | 5 (2.9 %) | at most 5 % | met |
| Plans with a bedroom larger than the living room | 38 (21.6 %) | 21 (12.0 %) | at most 15 % | met |
| Valid plans on the same drawings | 369 | 369 | none lost | met |
| Drawings per request | 27.2 | 30.0 (+10 %) | at most +20 % | met |

Two of the six targets were missed, both by less than three points. The rules were not changed after that. These requests are used up now.

What is left, in the 175 plans shown now: 32 of 258 bathrooms and toilets without space for a toilet, 13 without a shower, 11 of 59 dining rooms without space for a table,
9 of 175 kitchens without space for a fridge, 4 of 8 garages without space for a car, 12 plans with a kitchen without a window (no rule asks for one), 9 plans with a large hall.

Where each part of the improvement comes from (plans shown with nothing wrong): older code 31; doors, living room and garages 76; the best four of all found 82; up to 16 more drawings 103.

- **Garages:** the room lists were only tried on 12 requests (seed 615000). With garages of real size, a car fits in at least one plan for 9 of them instead of 4, but fewer drawings are valid: 37 instead of 57 of 384.
- **Time:** 20 other requests through the whole app, with furniture and files, took 10.2 s in the middle (6.5 to 17.3 s) on a laptop on battery. 12 of them got four plans, 3 got three and 5 got two.
- **Short descriptions** ("3+1, 110 m²"): 20 of 20 right by rule alone (target 17), 20 of 20 with the language model (target 18). The older 20 sentences: 17 right, 16 before. The author wrote both the rules and the sentences.

# Second round (29 December 2026): repair instead of rejecting

An outside review of the list above suggested garage doors, moving walls, open kitchens and more drawings. What was found on the used requests (seeds 610000, 615000, 620000), and what changed:

- **Garages had no garage door**, and a car was put anywhere it fitted. Now there is a 2.40 m door on an outside wall with 3 m of free ground in front, the car stands straight behind it, and one side
  stays free to get out. Under that rule 66 of 79 real garages hold a car. Every garage in 27 trial plans had an outside wall long enough.
- **"Garages" of 1.3 to 10 m² passed every check.** The size rules named every main room except the garage, and the step that gives rooms their names used that. A garage no car fits into (under 11.5 m² or
  2.4 m wide) now makes a plan invalid. On the 12 garage requests 29 instead of 37 of 384 drawings are valid.
- **The only shower was behind a bedroom** in 13 of 112 homes with several bedrooms, in 0 of 80 real ones. No check looked at it. Now it counts as a fault.
- **Kitchens without a window** are about as common in real homes (8 of 259) as in ours (11 of 342). Where such a kitchen borders a living or dining room with a window, it now gets an opening 1.5 to 2.4 m wide
  instead of a door. Otherwise it counts as a fault.
- **Repair (`src/v2/adjust.py`):** where a room has no space for what it needs, a door moves to another place on its wall, or a wall moves by 10 to 60 cm. The changed plan has to pass every check, and less has to
  be wrong with the whole home. The outside stays, except that a garage may get up to 80 cm longer in a home of a chosen size.
- **More drawings:** up to 64 instead of 32, but only while fewer than four plans have passed. When none passes, the closest ones are shown, marked "Not a valid plan", with the rules they break.

Suggested, but not needed: doors could already open outwards, a car already needed a free rectangle and not only an area, and every drawing already had its own room list.

## Target, written down before measuring

Two new sets, drawn once: 60 requests (seed 650000), and 20 in which every home has a garage (seed 655000), 64 drawings each. The code of 28 December (`4362be6`) and this code choose from the same
drawings, the older one from the first 32 as it always did (`scripts/v2_choose.py`), and both are judged by this version (`scripts/v2_choose_report.py`), so garage doors, daylight in the kitchen and the way to the
shower count as faults for both.

- 60 requests: at least **70 %** of the plans shown have nothing wrong, and at least **85 %** of the first plans;
- at least **65 %** of the requests get four valid plans (in the trial 31 of 60 with 32 drawings);
- drawing, finishing and repairing takes at most **15 s** in the middle and **30 s** for nine of ten requests, on this laptop;
- 20 garage requests: a car can drive into at least **75 %** of the garages shown;
- no plan that breaks a rule is shown without saying so.

## Result of the second round (29 December 2026, run once)

The rules for the plans were not changed after the targets were committed (`35c9b1b`). 41 of the 60 requests were drawn on battery during the night, the rest in the afternoon.

| 60 new requests (seed 650000), 64 drawings each | Code of 28 December | This code | Target | |
|---|---|---|---|---|
| Plans shown with nothing wrong | 86 of 162 (53.1 %) | 154 of 194 (79.4 %) | 70 % | met |
| First plans with nothing wrong | 38 of 57 (66.7 %) | 55 of 60 (91.7 %) | 85 % | met |
| Requests with four valid plans | 24 of 60 (40.0 %) | 36 of 60 (60.0 %) | 65 % | **missed** |
| Requests without a valid plan | 3 | 0 | – | |
| Seconds to draw, finish and repair, in the middle | 10.2 | 17.3 | at most 15 | **missed** |
| The same, for nine of ten requests | 14.8 | 29.6 | at most 30 | met |
| Plans that break a rule and don't say so | – | 0 | 0 | met |

"Nothing wrong" is stricter than in the first round: garage doors, daylight in the kitchen and the way to the shower count too. By the rules of the first round it is 61.1 % and 83.5 % of the plans.

| 20 new requests, every home with a garage (seed 655000) | Code of 28 December | This code | Target | |
|---|---|---|---|---|
| A car can drive into the garage, valid plans | 0 of 53 (no garage doors) | 49 of 65 (75.4 %) | 75 % | met by a hair |
| The same, with the four plans marked "Not a valid plan" | – | 50 of 69 (72.5 %) | 75 % | **missed** |
| Plans with nothing wrong | 0 of 53 | 40 of 65 (61.5 %) | – | |
| First plans with nothing wrong | 0 of 19 | 18 of 19 (94.7 %) | – | |

The target said "of the garages shown", and those four plans are shown. So it is not counted as met. One of the 20 requests got no valid plan with either version.

What is left in the 194 plans: 18 with a bedroom larger than the living room, 7 of 314 bathrooms and toilets without space for a shower and 5 without space for a toilet, 5 of 69 dining rooms without space for a
table, 4 of 16 garages without space for a car, 3 kitchens without space for a fridge, 4 homes with every shower behind a bedroom, 1 kitchen without daylight, 1 plan with doors that hit each other.
75 of the 194 plans have a wall or door that was moved.

**Waiting time, after the measurement.** The graphics card used to wait while the plans were checked. Now it draws the next group in the meantime (`SIDE_BY_SIDE` in `src/v2/request.py`). On 20 of the same
requests all plans were identical, and the middle time to draw, finish and repair fell from 17.2 to 14.8 s (nine of ten within 24.6 s). These requests were used already, so this doesn't turn the missed target into a
met one. Through the whole app, with pictures and files, 20 of these requests took **18.8 s** in the middle (5.4 to 42.4 s; 18 of 20 within 30 s). On 28 December, 20 other requests had taken 10.2 s. This is the price of up
to 64 drawings and of the repairs. 12 of the 20 got four plans, 2 got three, 1 got two and 5 got one.

## Longer descriptions (29 December 2026, run once)

20 new sentences and their target were committed (`3fd3fea`) before the code that finds doubtful answers (`src/v2/doubt.py`). With the rules and `qwen2.5:3b` (`scripts/v2_words_eval.py --set long`):

| | Result | Target | |
|---|---|---|---|
| Wrong, and drawn all the same | 0 of 20 | at most 1 | met |
| Wishes that can't be drawn and are named on the page | 12 of 14 | at least 12 | met |
| Read correctly, but held back for a check | 5 | at most 6 | met |

Only 12 of the 20 were read completely right (no target was set for this). The other 8 filled in the form with a mistake, and the page asked to check it before drawing. The two wishes that were not named, an "open" kitchen and
an "open plan" living room, had one cause: the page hid every wish of the language model that contains the name of a room. That is fixed, and not measured again. Rules, sentences and expected answers have the same author.
