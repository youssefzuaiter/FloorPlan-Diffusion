# Presentation script

## 1 · Generating floor plans from two numbers

Good morning. My project is about generating floor plans automatically. The user gives only two numbers, the floor area and the number of rooms, and the system draws a floor plan that matches them. In the next few minutes I will explain how the system works, the data I used, the main problems I faced, and the results.

## 2 · Type a size and a room count, get a floor plan

This is the application. The user enters the area and the number of rooms and presses Generate. The system then produces three things: a floor plan, a validity check, and a 3D model that can be downloaded. Everything runs locally on a laptop, without an internet connection, and one plan takes about twenty seconds. In this example I asked for 80 square metres and four rooms. The plan passed all the checks, but the room count is not correct. I will explain why later in the presentation.

## 3 · Technology, data, diagram and issues

This slide gives an overview of the project. For the technology, I used a diffusion model, built in PyTorch and trained on Google Colab. After training, I exported it so it can run offline in a simple web interface. For the data, I used a public dataset of real floor plans and converted each plan into an image with three layers: walls, rooms, and doors and windows. The diagram shows the two stages of the system: training happens on Colab, and generation happens on the laptop. Finally, the last box lists the main technical problems and how I solved each one.

## 4 · From SVG drawings to three-channel masks

The dataset is CubiCasa5K, which contains 5,000 real floor plans. Each plan was converted into a small image, and the area and number of rooms were calculated directly from the drawing, so the labels are exact. I divided the data into training, validation and test sets by building. This means floors from the same building never appear in both training and testing, which keeps the evaluation fair. I also checked the sets for duplicates.

## 5 · Start from noise, remove it in 100 steps

The model works in two phases. In training, noise is added to a real floor plan, and the model learns to predict that noise. In generation, the process is reversed: the model starts from pure noise and removes it gradually, over one hundred steps, until a clean plan remains. At every step, the requested area and number of rooms are given to the model, and this is what guides the result.

## 6 · Speckled plans: the model was fine, the sampler was not

The most difficult problem appeared in the first results. The generated plans were covered in isolated pixels, which looked like the model had not learned. To check this, I gave the model a real plan with noise added, and it cleaned it correctly. This showed that the model itself was working. The real problem was in the sampling procedure, which started from the wrong point. After I changed the sampler, the noise almost disappeared, and no retraining was needed.

## 7 · Area is followed; room count is not yet

To evaluate the model, I tested it on 493 floors that it had never seen, and I compared it with randomly chosen real plans. The results show two things. First, the model follows the requested area better than the random baseline. Second, it does not follow the number of rooms well, because it often splits one room into several small pieces. About one third of the generated plans pass all the validity checks. I also confirmed that the model does not copy plans from the training data.

## 8 · Eight plans from the trained model

Here are some examples of generated plans. Grey shows walls, green shows rooms, and orange shows doors and windows. Some plans look realistic. In others, you can see rooms divided into small parts. This is the same problem that produced ten rooms instead of four in the example I showed at the beginning.

## 9 · Does a second conditioning route fix the room count?

To improve the room count, I tested a modified version of the model, which receives the two numbers through an additional path in the network. Before the test, I decided on a clear rule: I would only keep the new version if it was clearly better. On a small sample of sixteen floors it looked better. However, on the full set of 493 floors it was not, so I did not adopt it. This showed me the importance of testing on enough data before drawing conclusions.

## 10 · What comes next

To conclude, the system can generate realistic floor plans that follow the requested area, but the number of rooms still needs improvement. As next steps, I plan to complete the experiment with the modified model and then run a final evaluation on the test set, which has not been used so far. Thank you for listening. I am happy to answer your questions.
