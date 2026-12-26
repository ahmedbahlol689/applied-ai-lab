# Local Digit Classifier

Simple complete deep learning project for the course final pipeline:

Problem -> dataset -> neural network -> evaluation -> local web deployment.

The project runs fully locally. It does not use APIs, cloud services, or pretrained models.

## Idea

Users draw a digit from 0 to 9 in the browser. A locally trained neural network predicts the digit and returns class probabilities.

## Course Topics Covered

- Neural networks and forward propagation
- ReLU, Softmax, cross-entropy
- Backpropagation and mini-batch gradient descent
- Train/validation/test evaluation
- Data preprocessing and augmentation
- Local web deployment

## Project Structure

```text
local-digit-classifier/
  app.py
  requirements.txt
  README.md
  src/
    dataset.py
    model.py
    preprocess.py
    train.py
  web/
    index.html
    styles.css
    app.js
  models/
    digit_mlp.npz
    metrics.json
```

## Run

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Train the model:

```bash
python src/train.py
```

Start the local web app:

```bash
python app.py
```

Open:

```text
http://localhost:8000
```

## Notes

The training dataset is generated locally using installed system fonts. Random rotation, shifts, blur, and noise make the samples less perfect so the model learns a more realistic digit pattern.

If predictions are weak, retrain with more samples:

```bash
python src/train.py --samples-per-class 800 --epochs 35
```
