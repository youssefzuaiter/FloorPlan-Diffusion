# Keep the rooms you like and redraw the rest

Someone likes the kitchen and one bedroom of a plan, but not the rest. The app should draw new plans in which these rooms stay exactly where they are.

## Without training (26 December 2026, development homes only)

The weights we have were trained to draw whole homes. The usual way to make such a model keep something is to put the kept rooms back after every
step of the drawing (RePaint). Tried on 39 homes, made-up wishes, 1 to half of the rooms kept, 8 drawings each. A drawing counts when it passes every rule of the
app and the kept rooms are unchanged.

| Variant | Drawings that pass |
|---|---|
| Kept rooms put back after every step | 2.2 % |
| Every step 3 times | 4.8 % |
| Every step 6 times | 6.1 % |
| Kept rooms with less noise (.3, .6), or .3 and 3 times | 2.2 %, 2.6 %, 5.1 % |
| Start from the old plan (.8, .65) | 2.2 %, 1.6 % |
| Reconstruction guidance | 2.6 % |
| The kept rooms may float as a group, 3 times | 6.4 % |
| Going back 10 or 20 steps at a time (four variants) | 2.2 to 2.9 % |
| For comparison: the same lists of rooms, nothing kept | 24 to 27 % |

At 6 %, many homes would get no plan within the 32 tries of the app. On the new development homes used below, doing every step 3 times gives 4.8 % and the floating
group 3.8 %.

## With training

`src.v2.train --keep`: in most homes some rooms, 1 to all but one, are shown to the model finished, without noise and marked as kept. It only has to draw the others.

- **Start:** step 10,000 of the outline training, not its last step. The validation loss was lowest around there and then rose from 0.117 to 0.188 (docs/v2_long80k_results.md).
  A model that remembers training homes would complete kept rooms from memory.
- **Against memorizing:** `--stretch 0.12`, every home is made up to 12 % longer or shorter and wider or narrower at random.
- **Both kinds of request:** half of the homes come with their outline (`--outline_drop 0.5`), so that the rooms of a hand-drawn building can be kept too.
- 40,000 steps, batch 64, `notebooks/colab_v2_keep.ipynb`.

**Registered before the first training run:**

1. **Check at step 5,000:** at least **6 %** of the drawings for the 39 development homes pass (8 drawings each). If not, the run stops: it would be no better than without training.
2. **Which step:** the one of 10,000, 20,000, 30,000 and 40,000 with the most passing drawings on the development homes (39 by area, 19 with an outline, 8 drawings each). The check
   homes are not used for this.
3. **By area** (homes from 200 made-up wishes, seed 420000, 1 to half of the rooms kept): **at least 80 %** get a plan within 32 tries, with the kept rooms unchanged.
   Added on 26 December 2026, still before the training: 10 of the 200 wishes got no finished plan to start from, so this is measured on **190 homes**.
4. **In a given building** (homes for the outlines of 100 validation homes, seed 430000): **at least 80 %**, and the building stays exactly the same.
   Added on 26 December 2026, still before the training: 7 of the 100 outlines got no finished plan to start from, so this is measured on **93 homes**.
5. If 3 or 4 is missed, the app does not offer to keep rooms for that kind of request.

Reported, not decisive: how much the other rooms change, and the share of plans with a large hall. The test homes are not used.

## First run: stopped by the early check (26 December 2026)

At step 5,000, **7 of 312 drawings passed (2.2 %, needed 6 %)**, a plan within 8 tries for 6 of 39 homes. The run stopped as registered, and the check homes were not used.
Repeated on a Mac with the same weights and seed: exactly the same numbers. What was wrong, all on the 39 development homes, 8 drawings each (312):

| | Rooms fit together | Pass everything |
|---|---|---|
| 80,000-step weights, nothing kept | 65.1 % | 23.1 % |
| Finished outline model (step 40,000), nothing kept | 63.5 % | 20.8 % |
| **The start of this run (outline step 10,000), nothing kept** | 41.7 % | **8.7 %** |
| After 5,000 steps, nothing kept | 44.9 % | 10.6 % |
| After 5,000 steps, rooms kept | 19.6 % | 0.6 % (another seed: 2.2 %) |

1. **The start was too weak.** It was chosen for its low validation loss, but that says little about how many finished plans pass. The later weights draw more than twice as many usable homes.
2. **The homes came out 7 % too small.** Normally a plan is scaled to the requested area. Around kept rooms nothing can be scaled, so 35 of the 61 homes whose rooms fitted were
   more than 5 % off. Asking for the other rooms 10 % larger brings the median to -0.8 %, but alone it helps little: 16 instead of 9 of 624 drawings.
3. **The model had too little to hold on to.** In a given building, 12.5 % of the drawings already passed (19 homes, 152 drawings). When the outside of the old plan stays
   as well, the same weights pass **6.4 %** (19 of 296, 37 homes) instead of 2.9 %.

## Second run

Changes: it starts from the finished outline model (step 40,000), and **the outside of the building stays together with the kept rooms**. Only a plan whose outside the model can't be
given (several blocks, or more than 32 corners) is redrawn without it, with the other rooms asked 10 % larger. `--outline_drop 0.2`, as in the outline training; everything else as before.

This makes the promise of the app smaller: the kept rooms and the building stay, everything else inside is new.

**Registered before the second run:**

1. **Check at step 10,000:** at least **10 %** of the drawings for the 39 development homes pass (8 drawings each, seed 571000). If not, the run stops. Later than in the first run, because
   the model was still learning at step 5,000, and stricter, because at 6 % the 80 % below would be out of reach.
2. **Which step:** as before, on the development homes (seeds 571100, 571200).
3. **In the building of the old plan** (the 188 homes from made-up wishes): **at least 80 %** within 32 tries, kept rooms and outside unchanged. Homes without a usable outside count too.
4. **In a given building** (the 93 homes): **at least 80 %** within 32 tries.
5. If 3 or 4 is missed, the app does not offer to keep rooms for that kind of request.

The 93 check homes in a given building are the same as before. The other check homes had to be made again, because the outside of the building has to be stored with them.
Same wishes, same seed (420000), but not the same homes: **188 instead of 190, and 76 of them identical**. Why the rest came out differently was not found out; the 39 development
homes, made again in the same way, were all identical. 187 of the 188 have a usable outside. No trained model has redrawn any check home, old or new, so nothing about the result
was known when the new ones took their place.
