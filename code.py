# ==============================
# 1. IMPORT LIBRARIES
# ==============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================
# 2. LOAD DATASET
# ==============================
df = pd.read_csv("matches.csv")

print(df.head())


# ==============================
# 3. BASIC INFO
# ==============================
print(df.info())
print(df.describe())


# ==============================
# 4. DATA CLEANING
# ==============================
print(df.isnull().sum())

# Fill missing values
df['winner'].fillna("No Result", inplace=True)
df['city'].fillna("Unknown", inplace=True)


# ==============================
# 5. TOP WINNING TEAMS
# ==============================
top_teams = df['winner'].value_counts().head(10)

plt.figure()
top_teams.plot(kind='bar')
plt.title("Top Winning Teams in IPL")
plt.ylabel("Wins")
plt.show()


# ==============================
# 6. TOSS IMPACT
# ==============================
toss_win_match_win = df[df['toss_winner'] == df['winner']]

print("Toss Win = Match Win %:",
      (len(toss_win_match_win) / len(df)) * 100)


# ==============================
# 7. MATCHS PLAYED PER CITY
# ==============================
city_matches = df['city'].value_counts().head(10)

plt.figure()
city_matches.plot(kind='bar')
plt.title("Matches Played by City")
plt.ylabel("Matches")
plt.show()


# ==============================
# 8. ENCODE DATA FOR ML
# ==============================
df = df[['team1', 'team2', 'toss_winner', 'winner']]

df = pd.get_dummies(df)

# Target variable
X = df.drop('winner', axis=1)
y = df['winner']


# ==============================
# 9. TRAIN TEST SPLIT
# ==============================
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ==============================
# 10. MODEL BUILDING
# ==============================
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier()
model.fit(X_train, y_train)


# ==============================
# 11. PREDICTION
# ==============================
y_pred = model.predict(X_test)


# ==============================
# 12. ACCURACY
# ==============================
from sklearn.metrics import accuracy_score

print("Model Accuracy:", accuracy_score(y_test, y_pred))