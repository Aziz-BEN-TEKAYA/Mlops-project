import argparse

import mlflow

from model_pipeline import (
    MODEL_PARAMS,
    evaluate_model,
    load_model,
    log_to_mlflow,
    predict,
    prepare_data,
    save_model,
    setup_mlflow,
    train_model,
)


def main():
    parser = argparse.ArgumentParser(
        description="Pipeline ML : niveau d'études (Adult)"
    )
    parser.add_argument("--prepare", action="store_true", help="préparer les données")
    parser.add_argument(
        "--train", action="store_true", help="entraîner et sauvegarder le modèle"
    )
    parser.add_argument(
        "--evaluate", action="store_true", help="évaluer le modèle sauvegardé"
    )
    parser.add_argument(
        "--load", action="store_true", help="charger le modèle sauvegardé"
    )
    parser.add_argument(
        "--predict", action="store_true", help="prédire sur 5 exemples du test"
    )
    parser.add_argument("--all", action="store_true", help="prepare + train + evaluate")
    parser.add_argument(
        "--data", default="adult.data", help="chemin du fichier de données"
    )
    parser.add_argument("--model", default="model.joblib", help="chemin du modèle")
    parser.add_argument(
        "--n-estimators", type=int, help="nombre d'arbres (sinon MODEL_PARAMS)"
    )
    parser.add_argument("--max-depth", type=int, help="profondeur max des arbres")
    args = parser.parse_args()

    if not (
        args.prepare
        or args.train
        or args.evaluate
        or args.load
        or args.predict
        or args.all
    ):
        parser.print_help()
        return

    if args.load:
        model = load_model(args.model)
        print(
            f"Modèle chargé depuis {args.model} : {[step for step, _ in model.steps]}"
        )
        if not (
            args.prepare or args.train or args.evaluate or args.predict or args.all
        ):
            return

    X_train, X_test, y_train, y_test = prepare_data(args.data)

    if args.prepare or args.all:
        print(f"Train : {X_train.shape}  |  Test : {X_test.shape}")
        print("Répartition des niveaux (train) :")
        print(y_train.value_counts().sort_index().to_string())

    if args.train or args.all:
        params = dict(MODEL_PARAMS)
        if args.n_estimators:
            params["n_estimators"] = args.n_estimators
        if args.max_depth:
            params["max_depth"] = args.max_depth
        setup_mlflow()
        with mlflow.start_run(run_name="random-forest") as run:
            model = train_model(X_train, y_train, params=params)
            metrics = evaluate_model(model, X_test, y_test)
            version = log_to_mlflow(model, params, metrics, X_test, y_test)
            save_model(model, args.model)
        print(f"Modèle entraîné et sauvegardé -> {args.model}")
        print(f"Run MLflow : {run.info.run_id}  |  f1_macro = {metrics['f1_macro']}")
        print(f"Model Registry : education-level-classifier version {version}")

    if args.evaluate or args.all:
        model = load_model(args.model)
        metrics = evaluate_model(model, X_test, y_test)
        print("Métriques :", metrics)

    if args.predict:
        model = load_model(args.model)
        exemples = X_test.head(5)
        predictions = predict(model, exemples)
        for niveau_predit, niveau_reel in zip(predictions, y_test.head(5)):
            print(f"Niveau prédit : {niveau_predit}  |  niveau réel : {niveau_reel}")


if __name__ == "__main__":
    main()
