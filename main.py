import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

# 1. Đọc dữ liệu
fake = pd.read_csv("fake.csv")
true = pd.read_csv("true.csv")

# 2. Gắn nhãn
fake["label"] = 0
true["label"] = 1

# 3. Gộp dữ liệu
data = pd.concat([fake, true], ignore_index=True)

# 4. Kiểm tra
print(data.head())
# 5. X và y
x = data["text"]
y = data["label"]

# 6. Vectorize
cv = CountVectorizer(stop_words='english')
x = cv.fit_transform(x)

# 7. Train test split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)

# 8. Train model
model = MultinomialNB()
model.fit(x_train, y_train)

# 9. Đánh giá
accuracy = model.score(x_test, y_test)
print("Accuracy:", accuracy)
import matplotlib.pyplot as plt

# Đếm số lượng Fake vs Real
counts = data["label"].value_counts()

# Vẽ biểu đồ
bars = plt.bar(["Fake (0)", "Real (1)"], counts)

# Hiển thị số lên cột
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval, int(yval),
             ha='center', va='bottom')

plt.title("Distribution of Fake and Real News")
plt.xlabel("News Type")
plt.ylabel("Number of Articles")

plt.show()