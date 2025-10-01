!pip install ibm-watsonx-ai | tail -n 1
!pip install autoai-libs~=2.0 | tail -n 1
!pip install -U 'lale~=0.8.3' | tail -n 1
!pip install scikit-learn==1.3.* | tail -n 1
!pip install xgboost==2.0.* | tail -n 1
!pip install lightgbm==4.2.* | tail -n 1
!pip install snapml==1.14.* | tail -n 1
rom ibm_watsonx_ai.helpers import DataConnection
from ibm_watsonx_ai.helpers import ContainerLocation

training_data_references = [
    DataConnection(
        data_asset_id='138f0b28-9f4b-4df7-a4a1-bda637f64d3e'
    ),
]
training_result_reference = DataConnection(
    location=ContainerLocation(
        path='auto_ml/a35a1821-e84d-441b-ae3b-af6113d3488a/wml_data/0a3dd23a-de7a-4f5f-8770-a041258fe6e2/data/automl',
        model_location='auto_ml/a35a1821-e84d-441b-ae3b-af6113d3488a/wml_data/0a3dd23a-de7a-4f5f-8770-a041258fe6e2/data/automl/model.zip',
        training_status='auto_ml/a35a1821-e84d-441b-ae3b-af6113d3488a/wml_data/0a3dd23a-de7a-4f5f-8770-a041258fe6e2/training-status.json'
    )
)
experiment_metadata = dict(
    prediction_type='regression',
    prediction_column='Engine size',
    holdout_size=0.1,
    scoring='neg_root_mean_squared_error',
    csv_separator=',',
    random_state=33,
    max_number_of_estimators=3,
    training_data_references=training_data_references,
    training_result_reference=training_result_reference,
    deployment_url='https://au-syd.ml.cloud.ibm.com',
    project_id='d926fe84-3ac4-4be5-bb02-38aafe0cd04c',
    drop_duplicates=True,
    include_batched_ensemble_estimators=['BatchedTreeEnsembleRegressor(RandomForestRegressor)', 'BatchedTreeEnsembleRegressor(ExtraTreesRegressor)', 'BatchedTreeEnsembleRegressor(XGBRegressor)', 'BatchedTreeEnsembleRegressor(LGBMRegressor)', 'BatchedTreeEnsembleRegressor(SnapRandomForestRegressor)', 'BatchedTreeEnsembleRegressor(SnapBoostingMachineRegressor)'],
    feature_selector_mode='auto'
)
import getpass

api_key = getpass.getpass("Please enter your api key (press enter): ")
from ibm_watsonx_ai import Credentials

credentials = Credentials(
    api_key=api_key,
    url=experiment_metadata['deployment_url']
)
from ibm_watsonx_ai.experiment import AutoAI

pipeline_optimizer = AutoAI(credentials, project_id=experiment_metadata['project_id']).runs.get_optimizer(metadata=experiment_metadata)
from ibm_watsonx_ai.experiment import AutoAI
from ibm_watsonx_ai.experiment import AutoAI

pipeline_optimizer = AutoAI(credentials, project_id=experiment_metadata['project_id']).runs.get_optimizer(metadata=experiment_metadata)
pipeline_optimizer.get_params()
summary = pipeline_optimizer.summary()
best_pipeline_name = list(summary.index)[0]
summary
pipeline_model = pipeline_optimizer.get_pipeline()
pipeline_optimizer.get_pipeline_details()['features_importance']
sklearn_pipeline_model = pipeline_optimizer.get_pipeline(astype=AutoAI.PipelineTypes.SKLEARN)
from ibm_watsonx_ai import APIClient

client = APIClient(credentials=credentials)

if 'space_id' in experiment_metadata:
    client.set.default_space(experiment_metadata['space_id'])
else:
    client.set.default_project(experiment_metadata['project_id'])

training_data_references[0].set_client(client)
_, X_test, _, y_test = training_data_references[0].read(experiment_metadata=experiment_metadata, with_holdout_split=True, use_flight=True)
from sklearn.metrics import make_scorer

from autoai_libs.scorers.scorers import neg_root_mean_squared_error

scorer = make_scorer(neg_root_mean_squared_error)
score = scorer(sklearn_pipeline_model, X_test.values, y_test.values)
print(score)
pipeline_model.visualize()
pipeline_model.visualize()
target_space_id = input("Enter your space ID here (press enter): ")
from ibm_watsonx_ai.deployment import WebService

service = WebService(
    source_instance_credentials=credentials,
    target_instance_credentials=credentials,
    source_project_id=experiment_metadata['project_id'],
    target_space_id=target_space_id
)
service.create(
    model=best_pipeline_name,
    metadata=experiment_metadata,
    deployment_name='Best_pipeline_webservice'
)
print(service)
service.get_params()
