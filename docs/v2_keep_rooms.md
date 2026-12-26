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

**Registered before the training run:**

1. **Check at step 5,000:** at least **6 %** of the drawings for the 39 development homes pass (8 drawings each). If not, the run stops: it would be no better than without training.
2. **Which step:** the one of 10,000, 20,000, 30,000 and 40,000 with the most passing drawings on the development homes (39 by area, 19 with an outline, 8 drawings each). The check
   homes are not used for this.
3. **By area** (homes from 200 made-up wishes, seed 420000, 1 to half of the rooms kept): **at least 80 %** get a plan within 32 tries, with the kept rooms unchanged.
   Added on 26 December 2026, still before the training: 10 of the 200 wishes got no finished plan to start from, so this is measured on **190 homes**.
4. **In a given building** (homes for the outlines of 100 validation homes, seed 430000): **at least 80 %**, and the building stays exactly the same.
   Added on 26 December 2026, still before the training: 7 of the 100 outlines got no finished plan to start from, so this is measured on **93 homes**.
5. If 3 or 4 is missed, the app does not offer to keep rooms for that kind of request.

Reported, not decisive: how much the other rooms change, and the share of plans with a large hall. The test homes are not used.
