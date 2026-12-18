import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, confusion_matrix

# Шаг 1. Загружаем отзывы и смотрим, какие есть классы.
df = pd.read_csv("reviews.csv")
print("=== Шаг 1. Отзывы ===")
print(df.head(3))
print("Классы:", df["label"].value_counts().to_dict())
print("Слова:", df["text"].iloc[0].lower().split())

X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.25,
    stratify=df["label"], random_state=42
)
print("Размер train:", len(X_train), "Размер test:", len(X_test))

# Шаг 2. Создаём конвейер из TF-IDF и логистической регрессии.
pipe = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2)),
    LogisticRegression(max_iter=1000, random_state=42)
)
pipe.fit(X_train, y_train)
pred = pipe.predict(X_test)
print("\n=== Шаг 2. Результат модели ===")
print("Accuracy:", round(accuracy_score(y_test, pred), 3))
print("Матрица ошибок:\n", confusion_matrix(y_test, pred, labels=[0, 1]))
vec = pipe.named_steps["tfidfvectorizer"]
print("Размер словаря:", len(vec.get_feature_names_out()))
print("Форма TF-IDF:", vec.transform(X_test).shape)

# Шаг 3. Проверяем модель на новых сообщениях.
examples = [
    "отличная игра", "плохая игра",
    "не плохая игра", "ну просто гениально зависает"
]
print("\n=== Шаг 3. Новые сообщения ===")
for text, label, probs in zip(examples, pipe.predict(examples), pipe.predict_proba(examples)):
    print(text, "->", label, "p(1)=", round(probs[1], 3))

# Самостоятельная практика 1. Добавляем три собственных вымышленных отзыва.
print("\n=== Практика 1. Новые слова ===")
my_reviews = [
    "игра прекрасная, очень понравилась",       # позитивный
    "ужасная игра, больше не буду запускать",  # негативный
    "просто великолепно, опять всё сломалось"  # сарказм
]
my_labels = [1, 0, 0]
my_predictions = pipe.predict(my_reviews)
for review, expected, actual in zip(my_reviews, my_labels, my_predictions):
    print(review, "ожидалось:", expected, "прогноз:", actual)

# Самостоятельная практика 2. Сравниваем униграммы и биграммы на validation.
print("\n=== Практика 2. Слова или пары ===")
X_small_train, X_val, y_small_train, y_val = train_test_split(
    X_train, y_train, test_size=0.25,
    stratify=y_train, random_state=42
)
for ngrams in [(1, 1), (1, 2)]:
    model = make_pipeline(
        TfidfVectorizer(ngram_range=ngrams),
        LogisticRegression(max_iter=1000, random_state=42)
    )
    model.fit(X_small_train, y_small_train)
    val_pred = model.predict(X_val)
    print("ngram_range", ngrams, "validation accuracy:", round(accuracy_score(y_val, val_pred), 3))
    print("Прогноз для 'не плохая игра':", model.predict(["не плохая игра"])[0])

# Самостоятельная практика 3. Проверяем слово, которого нет в словаре.
print("\n=== Практика 3. Слово вне словаря ===")
unknown = "квазипиксель"
print("Ненулевых признаков:", vec.transform([unknown]).nnz)
print("Прогноз:", pipe.predict([unknown])[0])
print("Даже без известных слов модель выдаёт класс из-за свободного коэффициента.")

# Мини-челлендж. Проверяем фразу с отрицанием и сарказмом.
print("\n=== Мини-челлендж ===")
edge_case = "неплохая игра, но постоянно зависает"
print(edge_case, "->", pipe.predict([edge_case])[0])
print("Модель может ошибаться на отрицаниях и сарказме, потому что обучена на маленьком наборе.")
