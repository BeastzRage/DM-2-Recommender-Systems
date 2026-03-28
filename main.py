import recpack.algorithms
import scipy as sp
import pandas as pd
import torch
import warnings
import matplotlib.pyplot as plt

from recpack.datasets import Dataset
from recpack.pipelines import GridSearchInfo
from recpack.preprocessing.filters import MinItemsPerUser, MinUsersPerItem
from recpack.scenarios import StrongGeneralization, WeakGeneralization
import recpack.pipelines as pipelines
from recpack.util import get_top_K_ranks
from recpack.algorithms import EASE
from recpack.algorithms import Popularity


torch.serialization.safe_globals([recpack.algorithms.bprmf.MFModule])
torch.serialization.add_safe_globals([recpack.algorithms.bprmf.MFModule])
torch.serialization.safe_globals([torch.nn.modules.sparse.Embedding])
torch.serialization.add_safe_globals([torch.nn.modules.sparse.Embedding])
warnings.simplefilter("ignore", sp.sparse.SparseEfficiencyWarning)

#create a Recpack Dataset class to use our dataset within the recpack pipeline
class Movies(Dataset):

    ITEM_IX = "movieId"
    USER_IX = "userId"

    def __init__(self, path: str = "data", filename: str = None):
        Dataset.__init__(self, path, filename)

    def _load_dataframe(self) -> pd.DataFrame:
        return pd.read_csv(self.file_path)


def matrix2df(X) -> pd.DataFrame:
    """
    Helper function to convert a sparse matrix into dataframe.
    :param X:
    :return:
    """
    coo = sp.sparse.coo_array(X)
    return pd.DataFrame({
        "user_id": coo.row,
        "item_id": coo.col,
        "value": coo.data
    })

def scores2recommendations(
    scores: sp.sparse.csr_matrix,
    X_test_in: sp.sparse.csr_matrix,
    recommendation_count: int,
    prevent_history_recos = True
) -> pd.DataFrame:
    """
    Helper function to compute recommendations for users from a scores matrix.
    :param scores: scores matrix
    :param X_test_in: training data used to compute recommendations
    :param recommendation_count: amount of recommendations to generate
    :param prevent_history_recos: if True, prevent recommendations that have already been seen by the user
    :return: dataframe of recommendations
    """
    # ensure you don't recommend fold-in items
    if prevent_history_recos:
        scores[(X_test_in > 0)] = 0
    # rank items
    ranks = get_top_K_ranks(scores, recommendation_count)
    # convert to a dataframe
    df_recos = matrix2df(ranks).rename(columns={"value": "rank"}).sort_values(["user_id", "rank"])
    return df_recos


def analyze_models(tune_hyperparams = False):
    """
    computes metrics for a set of recommendation models and plots them on a bar chart
    recommendation models: Popularity, ItemKNN, EASE, SVD, NMF
    metrics: Precision@10, Recall@10, NDCG@10
    :param tune_hyperparams: tune hyperparameters for recommendation models using gridsearch if true, else use previously optimized values
    """
    dataset = Movies(path="data", filename="ratings_train.csv")

    dataset.add_filter(MinUsersPerItem(5, item_ix=dataset.ITEM_IX, user_ix=dataset.USER_IX))
    dataset.add_filter(MinItemsPerUser(5,item_ix=dataset.ITEM_IX, user_ix=dataset.USER_IX))

    X = dataset.load()

    strong_scenario = StrongGeneralization(frac_users_train=0.8, frac_interactions_in=0.8, validation=True ,seed=42)
    strong_scenario.split(X)

    pipeline_builder_strong = pipelines.PipelineBuilder()
    pipeline_builder_strong.set_data_from_scenario(strong_scenario)
    pipeline_builder_strong.set_optimisation_metric('NDCGK', 10)


    pipeline_builder_strong.add_algorithm('Popularity', params={'K':10})

    if tune_hyperparams:
        k_itemKNN = [(1 + x) * 5 for x in range(40)]
        pipeline_builder_strong.add_algorithm('ItemKNN', optimisation_info=GridSearchInfo({'K': k_itemKNN}))
    else:
        pipeline_builder_strong.add_algorithm('ItemKNN', params={'K':10})

    pipeline_builder_strong.add_algorithm('EASE')

    pipeline_builder_strong.add_metric('PrecisionK', 10)
    pipeline_builder_strong.add_metric('RecallK', 10)
    pipeline_builder_strong.add_metric('NDCGK', 10)

    pipeline_strong = pipeline_builder_strong.build()
    pipeline_strong.run()


    weak_scenario = WeakGeneralization(frac_data_in=0.8,validation=True, seed=42)
    weak_scenario.split(X)

    pipeline_builder_weak = pipelines.PipelineBuilder()
    pipeline_builder_weak.set_data_from_scenario(weak_scenario)
    pipeline_builder_weak.set_optimisation_metric('NDCGK', 10)


    if tune_hyperparams:
        # NFM takes a very long time to tune, 20x20 combinations of hyperparameters to test
        NMF_comp = [50 + x * 5 for x in range(21)] # [50 - 150]
        NMF_alpha = [(1 + x) * 0.001 for x in range(20)] # [0.001 - 0.02]
        pipeline_builder_weak.add_algorithm('NMF', params={'seed': 42}, optimisation_info=GridSearchInfo({'num_components': NMF_comp, 'alpha': NMF_alpha}))

        SVD_comp = [50 + x * 5 for x in range(21)] # [50 - 150]
        pipeline_builder_weak.add_algorithm('SVD', params={'seed': 42}, optimisation_info=GridSearchInfo({'num_components': SVD_comp}))

    else:
        pipeline_builder_weak.add_algorithm('SVD', params={'seed':42, 'num_components': 80})
        pipeline_builder_weak.add_algorithm('NMF', params={'seed':42,'num_components': 115, 'alpha': 0.007})


    pipeline_builder_weak.add_metric('PrecisionK', 10)
    pipeline_builder_weak.add_metric('RecallK', 10)
    pipeline_builder_weak.add_metric('NDCGK', 10)

    pipeline_weak = pipeline_builder_weak.build()
    pipeline_weak.run()

    print(pipeline_strong.get_metrics(short=True))
    print(pipeline_weak.get_metrics(short=True))

    metrics = pd.concat([pipeline_strong.get_metrics(short=True), pipeline_weak.get_metrics(short=True)])

    ax = metrics.plot(kind="bar", width=0.8)

    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f")

    plt.ylabel("Metric score")
    plt.title("Algorithm Metrics")
    plt.ylim(0, 1)
    plt.legend(title="Metric")
    plt.xticks(rotation=0)
    plt.show()

def plot_fitting_time():
    """
    plots the time it took to fit the models on a bar chart
    fitting times have to be manually entered as recpack does not store these values anywhere
    :return:
    """
    algorithms = ["ItemKNN", "EASE", "SVD", "NMF"]
    fit_times = [0.233, 1.56, 0.0981, 0.284]

    plt.figure()
    plt.bar(algorithms, fit_times)

    plt.xlabel("Algorithms")
    plt.ylabel("Execution Time (seconds)")
    plt.title("Model Fitting Time")

    plt.show()


def generate_recommendations():
    """
    runs a combination of EASE with Popularity fall back to generate recommendations for the given list of users

    """
    dataset = Movies(path="data", filename="ratings_train.csv")

    dataset.add_filter(MinUsersPerItem(5, item_ix=dataset.ITEM_IX, user_ix=dataset.USER_IX))
    dataset.add_filter(MinItemsPerUser(5, item_ix=dataset.ITEM_IX, user_ix=dataset.USER_IX))

    X = dataset.load()

    strong_scenario = StrongGeneralization(frac_users_train=0.8, frac_interactions_in=0.8, seed=42)
    strong_scenario.split(X)

    df_test = dataset._load_dataframe()

    # create index to id mapping
    item_ids = df_test['movieId'].unique()
    item_id_mapping = {old_id: new_id for new_id, old_id in enumerate(item_ids)}
    new_to_old_item_id_mapping = {v: k for k, v in item_id_mapping.items()}

    user_ids = df_test['userId'].unique()
    user_id_mapping = {old_id: new_id for new_id, old_id in enumerate(user_ids)}
    new_to_old_user_id_mapping = {v: k for k, v in user_id_mapping.items()}

    # train and run the EASE model
    X_train = strong_scenario.full_training_data.values
    ease = EASE()
    ease.fit(X_train)
    recs = ease.predict(X_train)

    # convert scores to recommendations and remap indices to original ids
    df_recos = scores2recommendations(recs, X_train, 10)
    df_recos = df_recos.drop('rank', axis=1)
    df_recos["user_id"] = df_recos["user_id"].replace(new_to_old_user_id_mapping)
    df_recos["item_id"] = df_recos["item_id"].replace(new_to_old_item_id_mapping)

    # group recommendations into a list for every user
    rec_lists = df_recos.groupby('user_id')["item_id"].apply(list).reset_index(name="recommendations")

    # run the Popularity model
    pop = Popularity(10)
    pop.fit(X_train)
    recs = pop.predict(X_train)

    # convert scores to recommendations and remap indices to original ids
    df_pop_recos = scores2recommendations(recs, X_train, 10, False)
    df_pop_recos = df_pop_recos.drop('rank', axis=1)
    df_pop_recos["user_id"] = df_pop_recos["user_id"].replace(new_to_old_user_id_mapping)
    df_pop_recos["item_id"] = df_pop_recos["item_id"].replace(new_to_old_item_id_mapping)

    # extract the list of recommendations to give to cold start users
    popularity_recommendations = df_pop_recos.groupby("user_id")['item_id'].apply(list)[1]


    # extract the list of users that need recommendations
    df_ratings = pd.read_csv("data/ratings_test.csv")
    user_ids = df_ratings["userId"].tolist()

    # assign EASE recommendations to users if present, otherwise Popularity recs
    rec_dict = dict(zip(rec_lists["user_id"], rec_lists["recommendations"]))
    result_df = pd.DataFrame({"user_id": user_ids})
    result_df["rec_list"] = result_df["user_id"].map(
        lambda uid: rec_dict.get(uid, popularity_recommendations)
    )

    # split recommendations into their own columns
    rec_cols = pd.DataFrame(
        result_df["rec_list"].tolist(),
        columns=[f"recommendation{i}" for i in range(1, 11)]
    )
    final_df = pd.concat([result_df[["user_id"]], rec_cols], axis=1)
    final_df.rename(columns={"user_id": "userId"}, inplace=True)
    # save to csv
    final_df.to_csv("data/ratings_test.csv", index=False)

def main():

    # when set to False, uses values obtained from previously running hyperparameter tuning (hardcoded)
    # when set to True, preforms gridsearch to optimize hyperparameters (takes a long time)
    optimize_hyperparam = False

    analyze_models(optimize_hyperparam)
    plot_fitting_time()
    generate_recommendations()
    return 0

if __name__ == "__main__":
    main()


