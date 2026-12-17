# Spam Message Detector using AI (Naive Bayes)

## About the Project

Spam Message Detector is a Machine Learning project developed using Python and the Naive Bayes classification algorithm.

This project identifies whether a given text message is Spam or Not Spam using Natural Language Processing (NLP) techniques.

## Features

- Detects spam and normal messages.
- Uses Machine Learning for text classification.
- Converts text into numerical features using CountVectorizer.
- Uses Multinomial Naive Bayes algorithm.
- Evaluates model performance using Accuracy Score.
- Allows users to test custom messages in the terminal.

## Technologies Used

- Python
- Scikit-learn
- Machine Learning
- Natural Language Processing (NLP)
- CountVectorizer
- Multinomial Naive Bayes

## Project Structure

```text
Spam-Message-Detector/
│
├── spam_detector.py
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/Spam-Message-Detector.git
```

### 2. Open Project Folder

```bash
cd Spam-Message-Detector
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Project

```bash
python spam_detector.py
```

## Example Output

```text
Accuracy: Model accuracy will be displayed

Enter a message (or type exit): Win a free iPhone now
Result: spam

Enter a message (or type exit): Please send me python notes
Result: not spam
```

## Machine Learning Algorithm

This project uses Multinomial Naive Bayes, a probabilistic algorithm commonly used for text classification.

CountVectorizer converts text messages into word-count features, which are then used by the model to classify messages.

## Future Improvements

- Use a real-world SMS Spam Collection dataset.
- Improve model accuracy and performance.
- Add a web interface using Flask or Streamlit.
- Save and load the trained model.
- Support bulk message classification.

## Author

Your Name

## License

This project is created for educational purposes.