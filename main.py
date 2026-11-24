import argparse

from model_pipeline import (
    evaluate_model,
    load_model,
    predict,
    prepare_data,
    save_model,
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
        model = train_model(X_train, y_train)
        save_model(model, args.model)
        print(f"Modèle entraîné et sauvegardé -> {args.model}")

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
