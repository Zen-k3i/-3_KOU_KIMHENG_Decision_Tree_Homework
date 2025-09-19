import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from rich.console import Console
from rich.panel import Panel
from question import questions

console = Console()

df = pd.read_csv("major_observation.csv")
console.print("[bold green]Dataset loaded successfully![/bold green]")

X = df.drop("Major", axis=1)
X = X.drop("Observation", axis=1)
y = df["Major"]

for col in X.columns:
    if X[col].dtype == object:
        X[col] = X[col].map({'yes': 1, 'no': 0})

le = LabelEncoder()
y_encoded = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42
)


clf = DecisionTreeClassifier()
clf.fit(X_train, y_train)
console.print(f"[bold blue]Model trained successfully! Test Accuracy: {clf.score(X_test, y_test):.2f}[/bold blue]")

def ask_questions():
    """
    Ask user questions and return responses as a dictionary
    Keys must match dataset feature columns
    """
    responses = {}
    feature_columns = X.columns.tolist()  # ensures answers match dataset
    if len(questions) != len(feature_columns):
        console.print("[bold red]Warning: Number of questions does not match dataset columns![/bold red]")
    for i, question in enumerate(questions):
        while True:
            answer = input(f"{question} (yes/no): ").strip().lower()
            if answer in ["yes", "no"]:
                responses[feature_columns[i]] = 1 if answer == "yes" else 0
                break
            else:
                console.print("[bold red]Invalid input! Please type 'yes' or 'no'.[/bold red]")
    return responses


def format_input(responses):
    """
    Convert user responses into a DataFrame suitable for prediction
    """
    return pd.DataFrame([responses])


def recommend_major(clf, responses):
    """
    Predict the major based on user responses
    """
    formatted_input = format_input(responses)
    pred = clf.predict(formatted_input)[0]
    major = le.inverse_transform([pred])[0]
    return major


def styled_output(major):
    """
    Display recommendation using Rich styling
    """
    console.print(Panel(f"[bold green]Recommended Major:[/bold green] {major}", border_style="cyan", padding=(1, 2)))

def main():
    console.print(
        Panel("[bold magenta]Welcome to Major Recommender![/bold magenta]", border_style="green", padding=(1, 2)))

    while True:
        console.print("\n[bold cyan]1. Get Major Recommendation[/bold cyan]")
        console.print("[bold red]2. Exit[/bold red]")
        choice = input("Enter your choice: ").strip()

        if choice == "1":
            responses = ask_questions()
            major = recommend_major(clf, responses)
            styled_output(major)
        elif choice == "2":
            console.print(
                Panel("[bold magenta]Thank you for using Major Recommender![/bold magenta]", border_style="yellow",
                      padding=(1, 2)))
            break
        else:
            console.print("[bold red]Invalid choice! Please select 1 or 2.[/bold red]")


if __name__ == "__main__":
    main()
