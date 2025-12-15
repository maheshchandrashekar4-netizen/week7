from data_load import load_data
from preprocess import build_preprocess_pipeline
from base_tree import build_base_tree
from bagging import build_bagging
from boosting import build_boosting
from evaluate import evaluate_model, cv_stability

def run():
    X_train, X_test, y_train, y_test = load_data()

    preprocess = build_preprocess_pipeline()
    X_train_p = preprocess.fit_transform(X_train)
    X_test_p = preprocess.transform(X_test)

    models = {
        "Decision Tree": build_base_tree(),
        "Bagging": build_bagging(),
        "Boosting": build_boosting()
    }

    for name, model in models.items():
        model.fit(X_train_p, y_train)
        metrics = evaluate_model(model, X_test_p, y_test)
        mean_f1, std_f1 = cv_stability(model, X_train_p, y_train)

        print(f"\n{name}")
        print(metrics)
        print(f"CV F1: {mean_f1:.3f} ± {std_f1:.3f}")

if __name__ == "__main__":
    run()
