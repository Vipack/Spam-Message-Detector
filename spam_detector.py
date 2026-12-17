# Spam Message Detector using AI (Naive Bayes)
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# 1. Data: example messages
spam = [
    "Win a free iPhone now", "Congratulations you won a lottery prize",
    "Claim your free reward today", "Urgent your account is blocked click this link",
    "Get cheap loan approval instantly", "You have been selected for a cash prize",
    "Free recharge offer click here", "Earn money from home no work needed",
    "Limited offer buy now and get discount", "Click to claim your free gift card",
    "Winner call now to collect your prize", "Verify your bank details to get cashback",
]
ham = [
    "Are you coming to college today", "Please send me the notes of python",
    "Lets meet at the library at five", "Mom said dinner is ready",
    "The exam is postponed to next week", "Can you call me after class",
    "I will submit the assignment tomorrow", "Happy birthday have a great day",
    "Did you finish the project report", "The bus is late I will reach soon",
    "Thanks for your help yesterday", "Our lecture starts at ten in the morning",
]
messages = spam + ham
labels = ["spam"] * len(spam) + ["not spam"] * len(ham)

# 2. Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    messages, labels, test_size=0.25, random_state=42, stratify=labels)

# 3. Convert text into word counts
vectorizer = CountVectorizer()
X_train_counts = vectorizer.fit_transform(X_train)
X_test_counts = vectorizer.transform(X_test)

# 4. Train the model
model = MultinomialNB()
model.fit(X_train_counts, y_train)

# 5. Check accuracy
predictions = model.predict(X_test_counts)
print("Accuracy:", round(accuracy_score(y_test, predictions) * 100, 2), "%")

# 6. Test your own messages
while True:
    text = input("\nEnter a message (or type exit): ")
    if text.lower() == "exit":
        break
    print("Result:", model.predict(vectorizer.transform([text]))[0])
