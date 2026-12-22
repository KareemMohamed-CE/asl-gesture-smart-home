# Gesture-Based Smart Home Control: Code and Results

Code for the paper *Gesture-Based Smart Home Control Using Computer Vision: A Modular Framework and Prototype*.

## Contents

| Path | What it is |
|---|---|
| `arduino/GestureRec/GestureRec.ino` | Arduino Mega program. Reads one letter over USB serial (9600 baud) and lights the matching LED: A on pin 2, B on pin 3, L on pin 4, V on pin 5. |
| `notebook/asl24_train_evaluate.ipynb` | Training and evaluation of the 24-letter ASL classifier, with the recorded outputs. |

## Results

Mean ± SD on held-out images.

| Model | Split | Runs | Accuracy |
|---|---|---|---|
| MobileNetV2, frozen | Block | 5 | 0.913 ± 0.007 |
| EfficientNetB0, frozen | Block | 5 | 0.928 ± 0.010 |
| ResNet50, frozen | Block | 5 | 0.909 ± 0.010 |
| MobileNetV2, frozen | Random | 5 | 0.992 ± 0.001 |
| MobileNetV2, fine-tuned | Block | 3 | 0.968 ± 0.005 |

In the block split, files are grouped into blocks of 100 consecutive files and each block goes entirely to training, validation, or testing.

## Known limitations

- **The external test set is not independent.** The notebook also tests on `danrasband/asl-alphabet-test`, called "external" in the code. Edited copies of some of its photographs were later found in the training dataset (cell 14). The external scores in the notebook outputs are therefore not evidence of performance on new images, and the paper does not report them.
- **Fine-tuning is incomplete.** The computing session ended during the fourth of five fine-tuning runs, so three are reported. Cell 12 was not run.
- **Trained models are not included.** The model files were lost when the session ended. Running the notebook trains them again.
- **The live webcam script is not included.** The paper gives its decision rule as pseudocode.

## Running it

- **Notebook:** open it in Google Colab, choose a GPU runtime, and run the cells in order. The datasets download from Kaggle automatically. The images are not stored in this repository.
- **Arduino:** open the `.ino` file in the Arduino IDE and upload it to an Arduino Mega with one LED and series resistor on each of pins 2 to 5.

## Datasets

- Training: `debashishsau/aslamerican-sign-language-aplhabet-dataset` (Kaggle)
- External: `danrasband/asl-alphabet-test` (Kaggle)
