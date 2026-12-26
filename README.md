# Applied AI lab

Four projects covering machine learning, search and data analysis.

| Project | What to try | Input |
| --- | --- | --- |
| [Digit classifier](digit-classifier/) | Draw a digit in the local web app and inspect class probabilities | Included model |
| [SMS classification](sms-spam.ipynb) | Compare the model's predictions with true labels in the confusion matrix | spam.csv with label and message in the first two columns |
| [News search](news-search.ipynb) | Retrieve similar BBC articles using TF-IDF and cosine similarity | bbc-text.csv |
| [Netflix catalog](netflix-catalog.ipynb) | Explore release dates, genres and catalog composition | netflix_titles.csv |

## Run the notebooks

Use a virtual environment and install Jupyter, numpy, pandas, nltk, scikit-learn, matplotlib, seaborn, plotly and wordcloud. Put your own copy of each dataset beside the corresponding notebook. Launch Jupyter from this directory and run cells in order. Some notebooks download NLTK resources.

The digit classifier has its own setup instructions. Dataset copies and personal notebook outputs are excluded.


## Additional prototypes

- [Course review](course-review/sample.py) isolates the transcript parser from a team graduation project. Run `python course-review/sample.py` to process two fictional records. No student files or university connections are included.
- [Digit drawing interface](DigitRecognition.jsx) is an independent React prototype. It expects a server-side /api/messages endpoint. It is separate from the offline classifier above.
