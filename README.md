# Toxic Comment Classifier

A web app that estimates how likely a comment is to be toxic. It uses a DistilBERT model fine-tuned on Wikipedia talk-page comments and runs in the browser with Streamlit.

On 22,549 test comments kept out of training, the model catches **83.0% of toxic comments**, and **87.2% of the comments it flags are toxic**.

## Results

All scores below come from the test set, which was used once, after training and threshold selection were finished.

| Model | PR-AUC | F1 (toxic) | Precision | Recall | Accuracy |
|---|---|---|---|---|---|
| **DistilBERT (this model)** | **0.931** | **0.851** | **0.872** | **0.830** | **0.969** |
| TF-IDF + logistic regression | 0.877 | 0.786 | 0.757 | 0.817 | 0.953 |
| Always "not toxic" | 0.106 | 0.000 | 0.000 | 0.000 | 0.894 |

Only about 1 in 10 comments is toxic, so doing nothing already gives 89.4% accuracy. PR-AUC and F1 say much more here.

The 95% interval is 0.924 to 0.938 for PR-AUC and 0.842 to 0.863 for F1. The PR-AUC gain over the baseline is between 0.047 and 0.063.

| Precision and recall | Confusion matrix |
|---|---|
| ![Precision-recall curve](results/pr_curve.png) | ![Confusion matrix](results/confusion_matrix.png) |

The model made 697 mistakes: 406 toxic comments missed and 291 harmless comments flagged.

**By type of toxicity:** it caught all 240 severely toxic comments and at least 94% of obscene, insulting and identity-hate comments. Threats are less certain (88%), with only 58 examples in the test set.

![Recall by type](results/recall_by_type.png)

The full scores are in [`results/metrics.json`](results/metrics.json). The false-alarm rates for identity words are in [`results/identity_false_alarms.csv`](results/identity_false_alarms.csv).

## Tech stack

- **Model:** PyTorch, Hugging Face Transformers (DistilBERT)
- **App:** Streamlit
- **Baseline and metrics:** scikit-learn, pandas, NumPy, SciPy
- **Charts:** Matplotlib
- **Training:** Google Colab, Tesla T4 GPU

## Dataset

[Jigsaw Toxic Comment Classification Challenge](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge): 159,571 Wikipedia talk-page comments labelled by people for six kinds of toxicity. Here a comment counts as toxic if it has any of the six labels.

| Split | Comments | Toxic |
|---|---|---|
| Train | 121,075 | 12,118 |
| Validation | 15,099 | 1,591 |
| Test | 22,549 | 2,395 |

**Avoiding data leakage:** 21,857 comments are related to at least one other comment through near-identical text, a shared run of 10 words, or the same IP signature. Related comments always stay in the same split. Repeated texts and texts with conflicting labels were removed.

## How it works

1. The comment is split into tokens by the DistilBERT tokenizer and cut at 128 tokens. There is no other text cleaning.
2. The model returns a toxicity score from 0% to 100%.
3. The app flags the comment if the score is above 50%.

**Training choices**

- Mistakes on toxic comments cost more in the loss, because they are the rare class.
- The best epoch was chosen by validation PR-AUC. Training stopped after 3 epochs and epoch 2 was kept.
- The best cutoff was found on validation data and built into the model, so that it sits at 50% in the app.

![Learning curves](results/learning_curves.png)

## How to run it

You need Python 3.10 or newer and [Git LFS](https://git-lfs.com), which downloads the model file.

```bash
git lfs install
git clone https://github.com/Mustanaly7/toxic-comment-classification.git
cd toxic-comment-classification

python -m venv venv
venv\Scripts\activate          # macOS or Linux: source venv/bin/activate
pip install -r requirements.txt

streamlit run app.py
```

**To train it again:** open [`notebooks/train_toxic_classifier.ipynb`](notebooks/train_toxic_classifier.ipynb) in Google Colab, choose a GPU runtime and select *Run all*. The dataset downloads automatically. Copy `toxic_comment_model/` from the downloaded `results.zip` into the project.

> The notebook shows real examples of the model's mistakes, including offensive language.

## Project structure

```
├── app.py                              Streamlit app
├── requirements.txt                    App dependencies
├── data/train.csv                      Jigsaw training data
├── notebooks/
│   └── train_toxic_classifier.ipynb    Training and evaluation, with outputs
├── results/                            Test metrics and charts
└── toxic_comment_model/                Trained model and tokenizer
```

## Limitations

- **It misses about 1 in 6 toxic comments.** Subtle hostility and sarcasm are the hardest. Severe and openly abusive comments are mostly caught.
- **It can flag friendly swearing**, because swear words are strongly linked to toxicity in the training data.
- **It is less fair to some groups.** Harmless comments that mention an identity word were wrongly flagged 2.6% of the time, against 1.4% for other harmless comments. For the word "gay" it was 7.0%, though from only 57 comments.
- **Scores are not exact probabilities.** Those between 60% and 90% tend to overstate the risk, and low scores between 10% and 20% understate it.
- **Long comments are cut** at 128 tokens, so anything after that is ignored.
- **It learned from English Wikipedia discussions.** Other languages, social media slang and newer expressions were not tested.
- **The labels are people's opinions**, and some are debatable.

It is a demonstration and should not remove comments or punish users without human review.

![Calibration](results/calibration.png)

## Possible improvements

- Read long comments in overlapping parts instead of cutting them
- Add harmless comments that mention identity groups, to reduce unfair flags
- Calibrate the scores so that they can be read as probabilities
- Predict the six kinds of toxicity separately
- Test on comments from other websites

## Credits

- **Data:** Jigsaw and Google, via Kaggle. The dataset is released under CC0, and the comment text is covered by Wikipedia's CC BY-SA 3.0 licence.
- **Base model:** [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased) by Hugging Face (Sanh et al., 2019), Apache 2.0 licence.
