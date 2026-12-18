import numpy as np


def test_recommendation_probabilities(recommendations):

    probabilities = recommendations[
        "AdoptionProbability"
    ]

    assert np.isfinite(
        probabilities
    ).all()

    assert probabilities.between(
        0, 1
    ).all()


def test_no_duplicate_customer_product(recommendations):

    assert not recommendations.duplicated(
        ["CustomerID", "RecommendedProduct"]
    ).any()


def test_recommendation_ranks_positive(recommendations):

    assert (
        recommendations["RecommendationRank"] >= 1
    ).all()


def test_all_recommendations_have_products(recommendations):

    assert recommendations[
        "RecommendedProduct"
    ].notna().all()