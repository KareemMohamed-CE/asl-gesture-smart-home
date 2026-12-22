# Gesture-Based Smart Home Control: Code and Results

Code for the paper *Gesture-Based Smart Home Control Using Computer Vision: A Modular Framework and Prototype*.

## Contents

| Path | What it is |
|---|---|
| `arduino/GestureRec/GestureRec.ino` | Arduino Mega program. Reads one letter over USB serial (9600 baud) and lights the matching LED: A on pin 2, B on pin 3, L on pin 4, V on pin 5. |
| `notebook/asl24_train_evaluate.ipynb` | Training and evaluation of the 24-letter ASL classifier, with the recorded outputs. |
| `experiments/` | Follow-up experiments, run on a laptop CPU: multi-frame agreement, the last two fine-tuning splits, near-duplicate subsets, and altered image conditions. `removed.json` lists the images left out of the main dataset. |
| `results/` | Result tables (CSV) written by the scripts in `experiments/`. |
| `models/` | Models trained on the laptop: `head_split0`-`4.keras` (classification heads for the frozen MobileNetV2 features) and `finetuned_split3.keras`, `finetuned_split4.keras` (complete models, 160x160 RGB input, values 0-255). |
| `rest_hub/` | Reference hub for the REST pathway with simulated devices, a client, and the test and measurement script with its results. |
| `latency_benchmark.py` | Timing of preprocessing and inference. |

## Results

Mean ± SD on held-out images.

| Model | Split | Runs | Accuracy |
|---|---|---|---|
| MobileNetV2, frozen | Block | 5 | 0.913 ± 0.007 |
| EfficientNetB0, frozen | Block | 5 | 0.928 ± 0.010 |
| ResNet50, frozen | Block | 5 | 0.909 ± 0.010 |
| MobileNetV2, frozen | Random | 5 | 0.992 ± 0.001 |
| MobileNetV2, fine-tuned | Block | 5 | 0.966 ± 0.005 |

In the block split, files are grouped into blocks of 100 consecutive files and each block goes entirely to training, validation, or testing.

On test images without a near-duplicate in the training data (more than 2 bits of hash difference), accuracy was 0.765 for the frozen model (5 splits) and 0.894 for the fine-tuned model (2 splits).

## Known limitations

- **The external test set is not independent.** The notebook also tests on `danrasband/asl-alphabet-test`, called "external" in the code. Edited copies of some of its photographs were later found in the training dataset (cell 14). The external scores in the notebook outputs are therefore not evidence of performance on new images, and the paper does not report them.
- **Fine-tuning ran on two machines.** Splits 0 to 2 were trained in the notebook on a Colab GPU, whose session ended during the fourth run. Splits 3 and 4 were trained on a laptop CPU with the same data and settings. Cell 12 of the notebook was not run.
- **Models of the Colab runs are not included.** They were lost when the session ended. The frozen heads here come from a repeat on the laptop (accuracy 0.911, compared with 0.913 in the notebook).
- **Image sequences are not video.** The multi-frame test uses consecutive dataset files.
- **The REST hub controls simulated devices only.** All measurements ran on one computer without a network.
- **The live webcam script is not included.** The paper gives its decision rule as pseudocode.

## Running it

- **Notebook:** open it in Google Colab, choose a GPU runtime, and run the cells in order. The datasets download from Kaggle automatically. The images are not stored in this repository.
- **Follow-up experiments:** create a folder `run` with an empty folder `out`, the unpacked main dataset in `main`, and `removed.json`. Then run the scripts in order, for example `python experiments/1_baseline_and_multiframe.py run`. Fine-tuning one split takes about 3 to 4 hours on a laptop CPU. The second script trains all five splits; we stopped it after splits 3 and 4.
- **REST hub:** `cd rest_hub`, then `python test_and_measure.py results.json`. It needs only the Python standard library.
- **Arduino:** open the `.ino` file in the Arduino IDE and upload it to an Arduino Mega with one LED and series resistor on each of pins 2 to 5.

## Datasets

- Training: `debashishsau/aslamerican-sign-language-aplhabet-dataset` (Kaggle)
- External: `danrasband/asl-alphabet-test` (Kaggle)
