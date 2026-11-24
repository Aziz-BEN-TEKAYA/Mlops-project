"""Déploiement Prefect : planification et lancement à la demande (atelier 3, étape 5).

Usage (terminal 2, avec le serveur lancé dans le terminal 1) :
    prefect config set PREFECT_API_URL="http://127.0.0.1:4200/api"
    python deploiement_prefect.py

Puis, dans le terminal 3 :
    prefect deployment ls
    prefect deployment run 'all/ml-pipeline-all'
"""

from prefect import serve
from prefect.client.schemas.schedules import CronSchedule

from pipeline_prefect import (
    flow_all,
    flow_code,
    flow_evaluate,
    flow_install,
    flow_predict,
    flow_train,
)

if __name__ == "__main__":
    # Pipeline complet : tous les jours à 02:00 (heure de Tunis)
    all_deployment = flow_all.to_deployment(
        name="ml-pipeline-all",
        schedules=[CronSchedule(cron="0 2 * * *", timezone="Africa/Tunis")],
        tags=["mlops", "full-pipeline"],
    )
    # Les autres flows : lancement à la demande uniquement
    train_deployment = flow_train.to_deployment(
        name="ml-pipeline-train", tags=["mlops", "training"]
    )
    evaluate_deployment = flow_evaluate.to_deployment(
        name="ml-pipeline-evaluate", tags=["mlops", "evaluation"]
    )
    code_deployment = flow_code.to_deployment(
        name="ml-pipeline-code", tags=["mlops", "quality"]
    )
    predict_deployment = flow_predict.to_deployment(
        name="ml-pipeline-predict", tags=["mlops", "prediction"]
    )
    install_deployment = flow_install.to_deployment(
        name="ml-pipeline-install", tags=["mlops", "setup"]
    )

    # serve() enregistre les déploiements auprès du serveur et reste à
    # l'écoute pour exécuter les flows (rôle de "worker")
    serve(
        all_deployment,
        train_deployment,
        evaluate_deployment,
        code_deployment,
        predict_deployment,
        install_deployment,
    )
