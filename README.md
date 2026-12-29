# Smart Home Control Using ASL Hand Gestures: Code and Results

Code for the paper *Smart Home Control Using ASL Hand Gestures and Lightweight Computer Vision*.

The recognizer averages two small models: a MobileNetV2 image network and a classifier of 21 hand landmarks (MediaPipe Hands). It covers the 24 static letters of the American Sign Language alphabet.

## Main results

| Recognizer | People not seen in training | Test part of the main dataset |
|---|---|---|
| **Combined** | **90.9 ± 2.7 %** | **98.6 ± 0.1 %** |
| Image network alone | 86.7 ± 3.5 % | 96.5 ± 0.1 % |
| Landmark classifier alone | 84.4 ± 5.3 % | 79.8 ± 0.2 % |

Mean ± SD over five recognizers. For each one, a different person of the ASL Finger Spelling Dataset was left out of training and used for testing. Images in which no hand was found count as errors of the landmark classifier.

<!-- repeats -->
The same training was repeated with other settings (`recognizer/extra.py`, every run is listed in `results_recognizer/extra_runs.jsonl`):

| Training of the combined recognizer | People not seen in training | Test part of the main dataset |
|---|---|---|
| Both datasets (main run) | 90.9 ± 2.7 % | 98.6 ± 0.1 % |
| Both datasets, random seed 1 | 90.5 ± 3.2 % | 98.7 ± 0.1 % |
| Both datasets, random seed 2 | 90.5 ± 3.1 % | 98.6 ± 0.1 % |
| The four other people only | 90.5 ± 3.1 % | 46.2 ± 1.3 % |
| Main dataset and two people instead of four | 84.3 ± 3.9 % | 98.6 ± 0.2 % |
| Main dataset and one person instead of four | 77.6 ± 7.0 % | 98.6 ± 0.1 % |
| Main dataset only | 48.3 % | 98.6 % |
| Both datasets, EfficientNetB0 instead of MobileNetV2 | 91.0 ± 3.1 % | 98.7 ± 0.1 % |
| Both datasets, ResNet50 instead of MobileNetV2 | 92.5 ± 2.7 % | 99.1 ± 0.1 % |
<!-- end of repeats -->

Adapting the recognizer to one new person: only the last layer of each branch is retrained with a few labeled images of that person (`recognizer/personal.py`, every setting tried is listed in `results_recognizer/personal.json`). Accuracy of the combined recognizer, mean over the five people:

| Images per letter of the new person | 0 | 1 | 3 | 5 | 10 |
|---|---|---|---|---|---|
| Taken from one short moment | 89.9 % | 91.9 % | 92.8 % | 93.6 % | 93.8 % |
| Spread over the first half of the recording | 89.9 % | 92.4 % | 94.4 % | 95.2 % | 96.5 % |
| Drawn at random (tested on all other images) | 90.9 % | 93.2 % | 95.7 % | 96.6 % | 97.6 % |

The first two rows are tested on the last 40 % of each recording. Use images of all 24 letters: with images of the four control gestures only, false commands became more frequent.

## Contents

| Path | What it is |
|---|---|
| `recognizer/` | Training and tests of the recognizer. `ASL24_Final_Kaggle.ipynb` runs everything in order. The same scripts are also stored as separate files (table below). |
| `models/` | Trained models. `image_network_X.keras` and `landmark_classifier_X.keras` were trained without person X (A to E). The other files belong to the earlier experiments. |
| `results_recognizer/` | Recorded results of the recognizer: accuracy, macro F1, and top-3 accuracy per person, confusion matrices, threshold curves, replayed sequences, near-duplicates, altered images, repeated runs, and the adaptation to a new person. `scores/` and `predictions/` hold the output of the main run. |
| `figures/figures.py` | Draws the result figures of the paper from `results_recognizer/`. |
| `timing/` | Timing of both branches on the prototype laptop, with the recorded times. |
| `arduino/GestureRec/GestureRec.ino` | Arduino Mega program. Reads one letter over USB serial (9600 baud) and lights the matching LED: A on pin 2, B on pin 3, L on pin 4, V on pin 5. |
| `rest_hub/` | Reference hub for the REST pathway with simulated devices, a client, and the test script with its results. |
| `experiments/`, `notebook/`, `results/` | Earlier experiments with one image network and one dataset. The paper uses them for the comparison of a random split with a block split. |

Scripts in `recognizer/`:

| Script | Purpose |
|---|---|
| `fs5_index.py`, `index_main.py` | List the images of the two datasets |
| `lm_extract_n.py` | Extracts the hand landmarks with MediaPipe Hands |
| `header.py`, `signer.py` | Block split of the main dataset, pixel cache, and tests of single-dataset networks on new people |
| `plus3.py` | Trains the image network without one person and tests it |
| `final2.py` | Trains the landmark classifier, averages both branches, and replays image sequences through the decision rule |
| `pool.py` | Ablation with milder augmentation |
| `audit.py` | Recomputes every score from the saved predictions and checks that training and test images never mix |
| `analysis.py` | Results per letter, thresholds, agreement of the two branches, fusion weights, and altered images |
| `altered.py`, `altered_landmarks.py` | The six image alterations |
| `neardup.py` | Hash distance of each test image to the closest training image |
| `extra.py` | Repeats with other random seeds, with only one of the two training datasets, with fewer people, or with another backbone |
| `confidence.py` | How often errors on new people have a high probability |
| `personal.py`, `personal_time.py` | Adapts the last layer of both branches to one new person, and measures how long that takes |
| `removed.json` | Files of the main dataset that resemble images of `danrasband/asl-alphabet-test` and were left out (1,438 of them show one of the 24 letters) |

## Running it

- **Recognizer:** extract the landmarks of both datasets with `lm_extract_n.py` (about 2 hours on a laptop), then run `ASL24_Final_Kaggle.ipynb` on a GPU. The notebook downloads both image datasets. All settings were fixed before the results were seen.
- **Timing:** `python timing/latency_benchmark.py MobileNetV2 1` and `python timing/landmark_latency.py PHOTO_FOLDER out.json`; memory of the landmark branch with `python timing/landmark_memory.py PHOTO_FOLDER out.json`.
- **REST hub:** `cd rest_hub`, then `python test_and_measure.py results.json`. It needs only the Python standard library.
- **Arduino:** open the `.ino` file in the Arduino IDE and upload it to an Arduino Mega with one LED and series resistor on each of pins 2 to 5.

## Known limitations

- **Few people.** New people are represented by five signers recorded under similar conditions. The adaptation to a new person was tested within one recording session.
- **Not yet live.** The combined recognizer was tested on recorded images and replayed image sequences. The live prototype used an earlier image classifier. Its webcam script is not included; the decision rule is given as pseudocode in the paper and implemented in `final2.py` (function `dispatches`).
- **Simulated devices.** The REST hub controls simulated devices on one computer, and LEDs stand in for household devices.
- **The external test set of the earlier notebook is not independent.** `notebook/` also tests on `danrasband/asl-alphabet-test`. Edited copies of some of its photographs were later found in the training dataset, so those scores are not evidence of performance on new images. The paper does not report them.

## Datasets

The images are not stored in this repository.

- Main dataset: `debashishsau/aslamerican-sign-language-aplhabet-dataset` (Kaggle)
- New people: ASL Finger Spelling Dataset, set A, color images (N. Pugeault and R. Bowden, 2011), University of Surrey
