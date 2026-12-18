def test_model_status_valid(recommendations):

    allowed_statuses = {
        "Candidate",
        "Experimental"
    }

    assert set(
        recommendations["ModelStatus"]
    ).issubset(allowed_statuses)


def test_eligibility_not_automatically_approved(
    recommendations
):

    assert (
        recommendations["EligibilityStatus"]
        == "Not Evaluated"
    ).all()


def test_marketing_consent_not_assumed(
    recommendations
):

    assert (
        recommendations["MarketingConsentStatus"]
        == "Unknown"
    ).all()


def test_campaign_not_automatically_approved(
    recommendations
):

    assert (
        recommendations["CampaignApprovalStatus"]
        == "Not Approved"
    ).all()