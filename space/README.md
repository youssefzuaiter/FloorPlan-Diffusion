---
title: Floor plan generator
emoji: 📐
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 6.29.1
python_version: "3.12"
app_file: app.py
license: cc-by-nc-sa-4.0
short_description: Rooms and area in, up to four checked floor plans out
---

# Floor plan generator

Say how big the home is and which rooms it needs, or draw the outline of your building. A diffusion model draws the rooms, and a program turns them into a building with walls,
doors, windows and furniture. Only plans that pass every check are shown. Every plan can be downloaded as a picture, a sheet to print at 1:100, a CAD drawing (.dxf) and a 3D model (.glb).

These plans are first ideas, made by a computer. They are not checked by an architect and not for building.

- **Code, measurements and limits:** [github.com/youssefzuaiter/FloorPlan-Diffusion](https://github.com/youssefzuaiter/FloorPlan-Diffusion)
- **Training data:** [CubiCasa5K](https://zenodo.org/record/2613548) (Kalervo et al., 2019), CC BY-NC-SA 4.0. The weights carry the same licence: **not for commercial use**.
  The training homes are not included, only lists of their room types and sizes.
